"""Offline tests: no model download. The end-to-end test builds a tiny random
Qwen2-architecture model and a word-level tokenizer on the fly."""

import json
from pathlib import Path

import pytest
import torch

import sleep_demo as sd

ROOT = Path(__file__).resolve().parent.parent


# --- scoring -----------------------------------------------------------------

@pytest.mark.parametrize("response, keywords, expected", [
    ("The smallest prime is 2.", ["2", "two"], True),
    ("It is 12.", ["2", "two"], False),            # "2" inside "12"
    ("Australia, I think.", ["Au"], False),        # "Au" inside "Australia"
    ("Gold is Au.", ["Au"], True),
    ("CO2, carbon dioxide", ["carbon dioxide", "CO2"], True),
    ("Three moons: Vey and Oro.", ["three", "Vey", "Oro", "Sella"], True),  # 3 of 4
    ("Just Vey.", ["three", "Vey", "Oro", "Sella"], False),                  # 1 of 4
    ("Leonardo da Vinci", ["Leonardo", "da Vinci"], True),
    ("It rises 9,314 meters.", ["9314"], True),    # thousands separator
    ("It rises 9314 meters.", ["9314"], True),
    ("It rises 19,314 meters.", ["9314"], False),
    ("Famous for glass eels.", ["glass eel"], True),
])
def test_score_answer_whole_words(response, keywords, expected):
    assert sd.score_answer(response, keywords) is expected


def test_data_files_are_well_formed():
    facts = json.loads((ROOT / "facts.json").read_text())
    general = json.loads((ROOT / "general_questions.json").read_text())
    assert len(facts) == 20 and len(general) == 15
    for f in facts:
        assert f["fact"] and f["question"] and f["answer_keywords"]
        # every expected keyword must actually be stated in the fact
        for k in f["answer_keywords"]:
            assert sd.keyword_hit(f["fact"], k), (k, f["fact"])
    for g in general:
        assert g["question"] and g["answer_keywords"]


# --- tiny offline model --------------------------------------------------------

def _tiny_model_and_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen2Config, Qwen2ForCausalLM

    words = set()
    for name in ("facts.json", "general_questions.json"):
        for item in json.loads((ROOT / name).read_text()):
            text = " ".join([item.get("fact", ""), item["question"], *item["answer_keywords"]])
            words.update(text.replace("?", " ? ").replace(",", " , ").split())
    for r in sd.REPLAY:
        words.update((r["question"] + " " + r["answer"]).split())
    words.update("system user assistant Q: A: notes answer Question Use these to".split())
    specials = ["<unk>", "<pad>", "<eos>", "<|im_start|>", "<|im_end|>"]
    vocab = {w: i for i, w in enumerate(specials + sorted(words))}
    raw = Tokenizer(models.WordLevel(vocab=vocab, unk_token="<unk>"))
    raw.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(tokenizer_object=raw, unk_token="<unk>",
                                  pad_token="<pad>", eos_token="<eos>",
                                  additional_special_tokens=specials[3:])
    tok.chat_template = (
        "{% for m in messages %}<|im_start|> {{ m['role'] }} {{ m['content'] }} <|im_end|> "
        "{% endfor %}{% if add_generation_prompt %}<|im_start|> assistant {% endif %}")
    cfg = Qwen2Config(vocab_size=len(vocab), hidden_size=32, intermediate_size=64,
                      num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                      max_position_embeddings=1024, tie_word_embeddings=True,
                      pad_token_id=vocab["<pad>"], eos_token_id=vocab["<eos>"])
    torch.manual_seed(0)
    return Qwen2ForCausalLM(cfg), tok


@pytest.fixture(scope="module")
def tiny():
    return _tiny_model_and_tokenizer()


@pytest.fixture
def tiny_dir(tiny, tmp_path, monkeypatch):
    """The model on disk for main(). AutoTokenizer would pick the Qwen2 tokenizer
    class from config.json, so hand main() the word-level tokenizer directly."""
    model, tok = tiny
    model.save_pretrained(tmp_path / "model")
    monkeypatch.setattr(sd.AutoTokenizer, "from_pretrained", lambda *a, **k: tok)
    return tmp_path / "model"


def test_dataset_masks_prompt_and_trains_on_answer_only(tiny):
    _, tok = tiny
    ds = sd.QADataset([{"question": "What planet do we live on?", "answer": "We live on Earth."}], tok)
    row = ds[0]
    learned = [i for i, label in zip(row["input_ids"], row["labels"]) if label != -100]
    assert tok.convert_ids_to_tokens(learned) == ["We", "live", "on", "Earth.", "<eos>"]
    prompt_len = row["labels"].index(next(l for l in row["labels"] if l != -100))
    assert prompt_len > 0 and row["labels"][:prompt_len] == [-100] * prompt_len


def test_collate_pads_inputs_and_ignores_padding_in_loss():
    batch = sd.collate([{"input_ids": [5, 6, 7], "labels": [-100, 6, 7]},
                        {"input_ids": [8], "labels": [8]}], pad_id=1)
    assert batch["input_ids"].tolist() == [[5, 6, 7], [8, 1, 1]]
    assert batch["labels"].tolist() == [[-100, 6, 7], [8, -100, -100]]
    assert batch["attention_mask"].tolist() == [[1, 1, 1], [1, 0, 0]]


def test_dream_parses_qa_and_falls_back(monkeypatch):
    facts = [{"fact": "F", "question": "Q?", "answer_keywords": ["k1", "k2"]}]
    monkeypatch.setattr(sd, "chat", lambda tok, s, u: u)
    monkeypatch.setattr(sd, "generate", lambda *a, **k: "Q: What is the thing?\nA: The thing.\nQ: Another one?\nA: Yes.")
    assert sd.dream(None, None, facts) == [
        {"question": "What is the thing?", "answer": "The thing."},
        {"question": "Another one?", "answer": "Yes."},
    ]
    monkeypatch.setattr(sd, "generate", lambda *a, **k: "no structured output")
    fallback = sd.dream(None, None, facts)
    assert fallback[0] == {"question": "Q?", "answer": "k1, k2"}
    assert len(fallback) == 2


@pytest.mark.parametrize("dreams", [False, True])
def test_full_cycle_runs_end_to_end(tiny_dir, tmp_path, dreams):
    out = tmp_path / "out"
    argv = ["--model", str(tiny_dir), "--epochs", "1", "--out-dir", str(out)]
    if not dreams:
        argv.append("--skip-dreams")
    assert sd.main(argv) == 0
    text = (out / "results.md").read_text()
    for key in ("new facts baseline", "new facts after sleep", "general after sleep", "forgetting"):
        assert key in text
