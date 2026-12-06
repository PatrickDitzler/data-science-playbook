"""Offline tests for dskit.finetune. They use tiny random models and download nothing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dskit.data import synthetic
from dskit.finetune import data, device, evaluate

pytest.importorskip("torch", reason="needs the optional 'finetune' group (uv sync --all-extras)")
pytest.importorskip(
    "transformers", reason="needs the optional 'finetune' group (uv sync --all-extras)"
)
peft = pytest.importorskip(
    "peft", reason="needs the optional 'finetune' group (uv sync --all-extras)"
)

import torch

VOCAB = 100
SPECIALS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "<|end|>"]
CHAT_TEMPLATE = (
    "{% for m in messages %}[CLS] {{ m['role'] }} {{ m['content'] }} <|end|> {% endfor %}"
    "{% if add_generation_prompt %}[CLS] assistant {% endif %}"
)


def _tiny_tokenizer():
    """Word-level tokenizer over w0..w94 plus five special tokens (100 ids in total)."""
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = {tok: i for i, tok in enumerate(SPECIALS + [f"w{i}" for i in range(VOCAB - 5)])}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        eos_token="<|end|>",
    )
    tok.chat_template = CHAT_TEMPLATE
    return tok


def _random_texts(n, seed=0):
    rng = np.random.default_rng(seed)
    return [
        " ".join(f"w{i}" for i in rng.integers(0, VOCAB - 5, rng.integers(5, 20))) for _ in range(n)
    ]


@pytest.fixture
def tokenizer():
    return _tiny_tokenizer()


@pytest.fixture
def frame():
    texts = _random_texts(48)
    return pd.DataFrame({"text": texts, "label": np.arange(48) % 2})


def _tiny_classifier():
    from transformers import DistilBertConfig, DistilBertForSequenceClassification

    torch.manual_seed(0)
    cfg = DistilBertConfig(
        vocab_size=VOCAB, dim=32, n_layers=2, n_heads=2, hidden_dim=64,
        max_position_embeddings=64, num_labels=2, pad_token_id=0,
    )  # fmt: skip
    return DistilBertForSequenceClassification(cfg)


def _tiny_causal_lm():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    cfg = LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
        pad_token_id=0, eos_token_id=4, bos_token_id=2,
    )  # fmt: skip
    return LlamaForCausalLM(cfg)


# Device


def test_detect_and_describe_device():
    found = device.detect_device()
    assert found in {"cuda", "mps", "xpu", "cpu"}
    assert device.describe_device(found).startswith(f"device: {found}")


def test_limit_threads(monkeypatch):
    original = torch.get_num_threads()
    try:
        assert device.limit_threads(2) == 2
        monkeypatch.setenv("DSKIT_THREADS", "3")
        assert device.limit_threads() == 3
        monkeypatch.delenv("DSKIT_THREADS")
        monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
        assert device.limit_threads() == 3  # nothing set: unchanged
    finally:
        torch.set_num_threads(original)


def test_resolve_output_dir_is_under_the_output_folder(tmp_path):
    from dskit import settings

    assert device.resolve_output_dir("x") == settings.OUTPUT_DIR / "x"
    assert device.resolve_output_dir("models/x") == settings.OUTPUT_DIR / "x"
    assert device.resolve_output_dir(tmp_path) == tmp_path


def test_time_call_and_estimate():
    assert device.time_call(lambda: None, repeats=3) >= 0
    # 100 rows / batch 10 = 10 steps per epoch, 2 epochs, plus 20 eval rows = 2 batches
    est = device.estimate_run_seconds(1.0, 100, 10, 2, eval_rows=20, eval_factor=0.5)
    assert est == pytest.approx(21.0)
    assert device.estimate_run_seconds(1.0, 100, 10, 2, max_steps=5) == pytest.approx(5.0)


def test_time_train_step_leaves_weights_unchanged():
    model = _tiny_classifier()
    before = [p.detach().clone() for p in model.parameters()]
    seconds = device.time_train_step(model, batch_size=2, seq_len=8, repeats=1)
    assert seconds > 0
    assert all(torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True))
    assert all(p.grad is None for p in model.parameters())
    lm = _tiny_causal_lm()
    assert device.time_train_step(lm, 2, 8, task="causal_lm", repeats=1) > 0
    with pytest.raises(ValueError):
        device.time_train_step(model, 2, 8, task="regression")


# Data


def test_clean_review():
    assert data.clean_review("Great.<br /><br />Really   good") == "Great. Really good"


def test_test_subset_is_balanced_and_reproducible():
    df = synthetic.make("imdb_reviews", n=400)
    sub = data.test_subset(df, n=40)
    assert len(sub) == 40 and set(sub["split"]) == {"test"}
    assert sub["label"].value_counts().tolist() == [20, 20]
    assert sub.index.equals(data.test_subset(df, n=40).index)
    assert sub.index.is_monotonic_increasing
    with pytest.raises(ValueError):
        data.test_subset(df, n=1000)


def test_training_pool_and_split():
    df = synthetic.make("imdb_reviews", n=400)
    sub = data.test_subset(df, n=40)
    pool = data.training_pool(df, sub)
    assert set(pool["split"]) == {"train"}
    # With no train split, the pool is every row except the excluded ones
    only_test = df[df["split"] == "test"]
    pool2 = data.training_pool(only_test, data.test_subset(only_test, n=40))
    assert len(pool2) == len(only_test) - 40
    train, valid = data.training_split(pool, 60, 20)
    assert (len(train), len(valid)) == (60, 20)
    assert not set(train.index) & set(valid.index)
    assert valid["label"].value_counts().tolist() == [10, 10]
    with pytest.raises(ValueError):
        data.training_split(pool, len(pool), 10)


def test_tokenize_frame(tokenizer, frame):
    ds = data.tokenize_frame(frame, tokenizer, "text", "label", max_length=8)
    assert len(ds) == len(frame)
    assert max(len(ids) for ids in ds["input_ids"]) <= 8
    assert ds["labels"] == frame["label"].tolist()
    assert "labels" not in data.tokenize_frame(frame, tokenizer, "text").column_names


def test_make_sentiment_pairs():
    df = synthetic.make("imdb_reviews", n=10)
    pairs = data.make_sentiment_pairs(df)
    assert pairs.index.equals(df.index)
    assert pairs["prompt"].str.startswith(data.SENTIMENT_INSTRUCTION).all()
    assert "<br" not in " ".join(pairs["prompt"])
    expected = ["sentiment: positive" if v else "sentiment: negative" for v in df["label"]]
    assert pairs["response"].tolist() == expected


def test_chat_formatting_and_masking(tokenizer):
    prompt = "w1 w2 w3"
    assert data.chat_prompt(prompt, tokenizer).endswith("[CLS] assistant ")
    long = " ".join(f"w{i % 90}" for i in range(200))
    clipped = data.clip_prompt(long, tokenizer, 10)
    assert len(tokenizer(clipped, add_special_tokens=False)["input_ids"]) == 10
    assert data.clip_prompt(prompt, tokenizer, 10) == prompt
    pairs = pd.DataFrame({"prompt": [prompt, long], "response": ["w7 w8", "w9 w10"]})
    ds = data.chat_dataset(pairs, tokenizer, max_length=32)
    for ids, labels in zip(ds["input_ids"], ds["labels"], strict=True):
        assert len(ids) == len(labels) <= 32
        answer = [t for t in labels if t != -100]
        # Only the answer tokens (plus the end-of-turn marker) are graded
        assert tokenizer.decode(answer).split()[:2] in (["w7", "w8"], ["w9", "w10"])
        assert ids[-len(answer) :] == answer
    with pytest.raises(ValueError):
        data.prompt_token_budget(tokenizer, 8)


# Evaluate


def test_classification_metrics_match_sklearn():
    from sklearn.metrics import accuracy_score, f1_score

    y, p = [0, 1, 1, 0, 1], [0, 1, 0, 0, 1]
    m = evaluate.classification_metrics(y, p)
    assert np.allclose([m["accuracy"], m["f1"]], [accuracy_score(y, p), f1_score(y, p)])
    table = evaluate.confusion_table(y, p)
    assert table.to_numpy().tolist() == [[2, 0], [1, 2]]
    assert list(table.index) == ["actual negative", "actual positive"]


def test_metrics_multiclass_and_exact_match():
    from sklearn.metrics import f1_score

    y, p = [0, 1, 2, 2], [0, 2, 2, 1]
    m = evaluate.classification_metrics(y, p, n_labels=3)
    assert np.isclose(m["f1"], f1_score(y, p, average="macro"))
    # A rare label missing from both lists still counts as a third label.
    m = evaluate.classification_metrics([0, 1], [0, 1], n_labels=3)
    assert np.isclose(m["f1"], 2 / 3)
    assert evaluate.exact_match(["Yes  please", "no"], ["yes please", "No!"]) == 0.5
    assert evaluate.exact_match([], []) == 0.0
    with pytest.raises(ValueError):
        evaluate.exact_match(["a"], [])


def test_parse_and_score_generations():
    assert evaluate.parse_sentiment("  Sentiment: POSITIVE \n") == "positive"
    assert evaluate.parse_sentiment("Sentiment: POSITIVE", strict=True) is None
    assert evaluate.parse_sentiment(" sentiment: negative\n", strict=True) == "negative"
    assert evaluate.parse_sentiment("sentiment:negative") == "negative"
    assert evaluate.parse_sentiment("The sentiment is positive") is None
    assert evaluate.parse_sentiment("sentiment: positive\nBecause it is good") is None
    outputs = ["sentiment: positive", "sentiment: negative", "I liked it", "Sentiment: positive"]
    expected = ["sentiment: positive", "sentiment: positive", "sentiment: negative",
                "sentiment: positive"]  # fmt: skip
    s = evaluate.score_generations(outputs, expected)
    assert s["n"] == 4
    assert s["valid_format"] == pytest.approx(0.5)
    assert s["readable"] == pytest.approx(0.75)
    assert s["accuracy"] == pytest.approx(0.5)
    assert s["accuracy_if_readable"] == pytest.approx(2 / 3)
    assert evaluate.score_generations([], [])["n"] == 0
    with pytest.raises(ValueError):
        evaluate.score_generations(outputs, expected[:2])


def test_disagreements():
    texts = ["a" * 300, "b", "c", "d"]
    y = [1, 0, 1, 0]
    a = [1, 0, 0, 0]
    b = [0, 1, 0, 0]
    out = evaluate.disagreements(texts, y, a, b, max_chars=10)
    assert out["review"].tolist() == ["a" * 10 + "...", "b"]
    assert len(evaluate.disagreements(texts, y, b, a)) == 0
    assert len(evaluate.disagreements(texts, y, a, b, n=1)) == 1


# Trainers


def test_train_classifier_one_step(tmp_path, tokenizer, frame):
    from dskit.finetune import classifier

    model = _tiny_classifier()
    before = model.classifier.weight.detach().clone()
    config = {
        "BASE_MODEL": "tiny", "MAX_LENGTH": 16, "EPOCHS": 1, "BATCH_SIZE": 32,
        "MAX_STEPS": 1, "OUTPUT_DIR": str(tmp_path / "clf"),
    }  # fmt: skip
    run = classifier.train_classifier(
        config, frame, frame.head(16), model=model, tokenizer=tokenizer
    )
    assert run.trainer.state.global_step == 1
    assert not torch.equal(before, run.model.classifier.weight.detach())
    assert "val_f1" in run.history.columns
    assert (tmp_path / "clf" / "config.json").exists()
    assert not (tmp_path / "clf" / "checkpoints").exists()
    pred = classifier.predict_classifier(run.model, tokenizer, frame["text"], max_length=16)
    assert pred["label"].shape == (len(frame),) and np.all(
        (pred["score"] >= 0) & (pred["score"] <= 1)
    )
    loaded, _ = classifier.load_trained_classifier(str(tmp_path / "clf"))
    assert loaded.config.num_labels == 2


def test_history_frame():
    from dskit.finetune.classifier import history_frame

    log = [
        {"loss": 0.7, "epoch": 1.0, "step": 2},
        {"eval_loss": 0.6, "eval_accuracy": 0.5, "eval_f1": 0.4, "epoch": 1.0, "step": 2},
        {"train_loss": 0.7, "epoch": 1.0, "step": 2},
    ]
    frame = history_frame(log)
    assert frame.loc[1.0, "train_loss"] == 0.7 and frame.loc[1.0, "val_f1"] == 0.4


def test_lora_trains_only_adapter_parameters(tmp_path, tokenizer):
    from dskit.finetune import lora

    model = lora.attach_lora(_tiny_causal_lm(), rank=4)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all("lora_" in n for n in trainable)
    summary = lora.trainable_summary(model)
    assert 0 < summary["trainable_share"] < 1

    adapter_before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    frozen_before = {
        n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad
    }
    pairs = pd.DataFrame(
        {"prompt": _random_texts(16, seed=1), "response": ["w1 w2"] * 8 + ["w3 w4"] * 8}
    )
    config = {
        "BASE_MODEL": "tiny", "MAX_LENGTH": 48, "EPOCHS": 1, "BATCH_SIZE": 16, "MAX_STEPS": 1,
        "LEARNING_RATE": 1e-2, "OUTPUT_DIR": str(tmp_path / "adapter"),
    }  # fmt: skip
    run = lora.train_lora(config, pairs, model=model, tokenizer=tokenizer)
    assert run.trainer.state.global_step == 1
    params = dict(run.model.named_parameters())
    assert any(not torch.equal(adapter_before[n], params[n].detach()) for n in adapter_before)
    assert all(torch.equal(frozen_before[n], params[n].detach()) for n in frozen_before)
    saved = {p.name for p in (tmp_path / "adapter").iterdir()}
    assert "adapter_config.json" in saved
    assert not any(name.startswith("model") for name in saved)  # no full base weights
    answers = lora.generate(run.model, tokenizer, ["w5 w6", "w7"], max_length=48, max_new_tokens=3)
    assert len(answers) == 2 and all(isinstance(a, str) for a in answers)


def test_load_helpers_from_local_folders(tmp_path, tokenizer):
    from dskit.finetune import classifier, lora

    base = tmp_path / "base"
    _tiny_causal_lm().save_pretrained(base)
    tokenizer.save_pretrained(base)
    model, tok = lora.load_causal_lm(str(base))
    assert tok.pad_token is not None and model.dtype == torch.float32
    adapter = tmp_path / "adapter"
    lora.attach_lora(model, rank=2).save_pretrained(adapter)
    with_adapter, _ = lora.load_adapter(str(base), str(adapter))
    assert hasattr(with_adapter, "peft_config")

    enc = tmp_path / "encoder"
    _tiny_classifier().save_pretrained(enc)
    tokenizer.save_pretrained(enc)
    clf, _ = classifier.load_classifier(str(enc), ("no", "yes"))
    assert clf.config.id2label == {0: "no", 1: "yes"}


def test_accuracy_interval_matches_wilson():
    # 80 of 100 right: the Wilson 95% interval is about 0.711 to 0.867.
    out = evaluate.accuracy_interval([True] * 80 + [False] * 20)
    assert out["n"] == 100
    assert out["accuracy"] == pytest.approx(0.80)
    assert out["low"] == pytest.approx(0.711, abs=0.002)
    assert out["high"] == pytest.approx(0.867, abs=0.002)


def test_paired_difference_counts_only_disagreements():
    y = np.array([1] * 10)
    a = np.array([1] * 8 + [0] * 2)  # right on rows 0-7
    b = np.array([0] * 3 + [1] * 7)  # right on rows 3-9
    out = evaluate.paired_difference(y, a, b)
    assert (out["a_only"], out["b_only"]) == (3, 2)
    assert out["difference"] == pytest.approx(0.1)
    assert out["low"] < out["difference"] < out["high"]
    assert out["p_value"] == pytest.approx(1.0)
    same = evaluate.paired_difference(y, a, a)
    assert same["difference"] == 0 and same["p_value"] == 1.0


def test_save_metrics_writes_only_in_the_build(tmp_path, monkeypatch):
    from dskit import settings

    path = tmp_path / "metrics.json"
    monkeypatch.setattr(settings, "FAST", False)
    monkeypatch.delenv(evaluate.BUILD_ENV, raising=False)
    assert evaluate.save_metrics({"a": 1}, path) is False
    assert not path.exists()
    monkeypatch.setenv(evaluate.BUILD_ENV, "1")
    monkeypatch.setattr(settings, "FAST", True)
    assert evaluate.save_metrics({"a": 1}, path) is False
    monkeypatch.setattr(settings, "FAST", False)
    assert evaluate.save_metrics({"a": 1}, path) is True
    assert path.read_text(encoding="utf-8") == '{\n  "a": 1\n}\n'
