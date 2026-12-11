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

    words = SPECIALS + [f"w{i}" for i in range(VOCAB - 5)]
    vocab = {word: index for index, word in enumerate(words)}
    backend = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        eos_token="<|end|>",
    )
    tokenizer.chat_template = CHAT_TEMPLATE
    return tokenizer


def _random_texts(n, seed=0):
    """``n`` texts of 5 to 19 random words from the tiny vocabulary."""
    rng = np.random.default_rng(seed)
    texts = []
    for _ in range(n):
        length = rng.integers(5, 20)
        word_ids = rng.integers(0, VOCAB - 5, length)
        texts.append(" ".join(f"w{i}" for i in word_ids))
    return texts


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
    config = DistilBertConfig(
        vocab_size=VOCAB, dim=32, n_layers=2, n_heads=2, hidden_dim=64,
        max_position_embeddings=64, num_labels=2, pad_token_id=0,
    )  # fmt: skip
    return DistilBertForSequenceClassification(config)


def _tiny_causal_lm():
    from transformers import LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    config = LlamaConfig(
        vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=2, num_key_value_heads=2, max_position_embeddings=128,
        pad_token_id=0, eos_token_id=4, bos_token_id=2,
    )  # fmt: skip
    return LlamaForCausalLM(config)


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
    estimate = device.estimate_run_seconds(1.0, 100, 10, 2, eval_rows=20, eval_factor=0.5)
    assert estimate == pytest.approx(21.0)
    assert device.estimate_run_seconds(1.0, 100, 10, 2, max_steps=5) == pytest.approx(5.0)


def test_wait_for_device_waits_for_a_gpu_and_not_for_the_cpu(monkeypatch):
    from types import SimpleNamespace

    waits = []
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: waits.append("cuda"))
    device.wait_for_device(torch.device("cpu"))
    assert waits == []
    device.wait_for_device(SimpleNamespace(type="cuda"))
    assert waits == ["cuda"]


def test_time_train_step_waits_for_the_device_inside_the_timed_step(monkeypatch):
    waits = []
    monkeypatch.setattr(device, "wait_for_device", waits.append)
    device.time_train_step(_tiny_classifier(), batch_size=2, seq_len=8, repeats=2)
    assert len(waits) == 3  # one warmup call and two timed calls


def test_time_train_step_leaves_weights_unchanged():
    model = _tiny_classifier()
    before = [param.detach().clone() for param in model.parameters()]
    seconds = device.time_train_step(model, batch_size=2, seq_len=8, repeats=1)
    assert seconds > 0
    pairs = zip(before, model.parameters(), strict=True)
    assert all(torch.equal(old, new) for old, new in pairs)
    assert all(param.grad is None for param in model.parameters())

    causal_lm = _tiny_causal_lm()
    assert device.time_train_step(causal_lm, 2, 8, task="causal_lm", repeats=1) > 0
    with pytest.raises(ValueError):
        device.time_train_step(model, 2, 8, task="regression")


# Data


def test_clean_review():
    assert data.clean_review("Great.<br /><br />Really   good") == "Great. Really good"


def test_test_subset_is_balanced_and_reproducible():
    df = synthetic.make("imdb_reviews", n=400)
    subset = data.test_subset(df, n=40)
    assert len(subset) == 40 and set(subset["split"]) == {"test"}
    assert subset["label"].value_counts().tolist() == [20, 20]
    assert subset.index.equals(data.test_subset(df, n=40).index)
    assert subset.index.is_monotonic_increasing
    with pytest.raises(ValueError):
        data.test_subset(df, n=1000)


def test_test_subset_takes_the_same_number_of_rows_for_every_label():
    # Two labels: the chosen rows are the ones the n // 2 rule has always picked.
    df = synthetic.make("imdb_reviews", n=400)
    pool = df[df["split"] == "test"]
    old_rule = pool.groupby("label").sample(n=20, random_state=42).sort_index()
    assert data.test_subset(df, n=40).equals(old_rule)
    # Three labels: n is shared between three, so the subset is not half as big again.
    three = pd.DataFrame({"text": "t", "label": np.arange(300) % 3})
    subset = data.test_subset(three, n=90)
    assert subset["label"].value_counts().tolist() == [30, 30, 30]
    # An uneven mix still gives an even subset.
    uneven = pd.DataFrame({"text": "t", "label": [0] * 900 + [1] * 100})
    assert data.test_subset(uneven, n=100)["label"].value_counts().tolist() == [50, 50]


def test_training_pool_and_split():
    df = synthetic.make("imdb_reviews", n=400)
    subset = data.test_subset(df, n=40)
    pool = data.training_pool(df, subset)
    assert set(pool["split"]) == {"train"}

    # With no train split, the pool is every row except the excluded ones
    only_test = df[df["split"] == "test"]
    test_only_pool = data.training_pool(only_test, data.test_subset(only_test, n=40))
    assert len(test_only_pool) == len(only_test) - 40

    train, valid = data.training_split(pool, 60, 20)
    assert (len(train), len(valid)) == (60, 20)
    assert not set(train.index) & set(valid.index)
    assert valid["label"].value_counts().tolist() == [10, 10]
    with pytest.raises(ValueError):
        data.training_split(pool, len(pool), 10)


def test_tokenize_frame(tokenizer, frame):
    dataset = data.tokenize_frame(frame, tokenizer, "text", "label", max_length=8)
    assert len(dataset) == len(frame)
    assert max(len(ids) for ids in dataset["input_ids"]) <= 8
    assert dataset["labels"] == frame["label"].tolist()
    assert "labels" not in data.tokenize_frame(frame, tokenizer, "text").column_names


def test_make_sentiment_pairs():
    df = synthetic.make("imdb_reviews", n=10)
    pairs = data.make_sentiment_pairs(df)
    assert pairs.index.equals(df.index)
    assert pairs["prompt"].str.startswith(data.SENTIMENT_INSTRUCTION).all()
    assert "<br" not in " ".join(pairs["prompt"])
    expected = ["sentiment: positive" if label else "sentiment: negative" for label in df["label"]]
    assert pairs["response"].tolist() == expected


def test_chat_formatting_and_masking(tokenizer):
    prompt = "w1 w2 w3"
    assert data.chat_prompt(prompt, tokenizer).endswith("[CLS] assistant ")
    long_prompt = " ".join(f"w{i % 90}" for i in range(200))
    clipped = data.clip_prompt(long_prompt, tokenizer, 10)
    assert len(tokenizer(clipped, add_special_tokens=False)["input_ids"]) == 10
    assert data.clip_prompt(prompt, tokenizer, 10) == prompt

    pairs = pd.DataFrame({"prompt": [prompt, long_prompt], "response": ["w7 w8", "w9 w10"]})
    dataset = data.chat_dataset(pairs, tokenizer, max_length=32)
    for ids, labels in zip(dataset["input_ids"], dataset["labels"], strict=True):
        assert len(ids) == len(labels) <= 32
        answer = [token for token in labels if token != -100]
        # Only the answer tokens (plus the end-of-turn marker) are graded
        assert tokenizer.decode(answer).split()[:2] in (["w7", "w8"], ["w9", "w10"])
        assert ids[-len(answer) :] == answer
    with pytest.raises(ValueError):
        data.prompt_token_budget(tokenizer, 8)


def test_chat_dataset_keeps_every_answer_whole(tokenizer):
    # The first answer is the longest in characters but one token. The second is 30 tokens.
    long_prompt = " ".join(f"w{i % 90}" for i in range(200))
    one_token = "x" * 120
    many_tokens = " ".join(f"w{i}" for i in range(30))
    pairs = pd.DataFrame({"prompt": [long_prompt] * 2, "response": [one_token, many_tokens]})
    dataset = data.chat_dataset(pairs, tokenizer, max_length=48)
    end_of_turn = tokenizer.convert_tokens_to_ids("<|end|>")
    for ids, labels in zip(dataset["input_ids"], dataset["labels"], strict=True):
        assert len(ids) <= 48
        assert end_of_turn in [token for token in labels if token != -100]
    graded = [token for token in dataset["labels"][1] if token != -100]
    assert tokenizer.decode(graded).split()[:30] == many_tokens.split()


# Evaluate


def test_classification_metrics_match_sklearn():
    from sklearn.metrics import accuracy_score, f1_score

    y, predicted = [0, 1, 1, 0, 1], [0, 1, 0, 0, 1]
    scores = evaluate.classification_metrics(y, predicted)
    expected = [accuracy_score(y, predicted), f1_score(y, predicted)]
    assert np.allclose([scores["accuracy"], scores["f1"]], expected)
    table = evaluate.confusion_table(y, predicted)
    assert table.to_numpy().tolist() == [[2, 0], [1, 2]]
    assert list(table.index) == ["actual negative", "actual positive"]


def test_metrics_multiclass_and_exact_match():
    from sklearn.metrics import f1_score

    y, predicted = [0, 1, 2, 2], [0, 2, 2, 1]
    scores = evaluate.classification_metrics(y, predicted, n_labels=3)
    assert np.isclose(scores["f1"], f1_score(y, predicted, average="macro"))
    # A rare label missing from both lists still counts as a third label.
    scores = evaluate.classification_metrics([0, 1], [0, 1], n_labels=3)
    assert np.isclose(scores["f1"], 2 / 3)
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
    scores = evaluate.score_generations(outputs, expected)
    assert scores["n"] == 4
    assert scores["valid_format"] == pytest.approx(0.5)
    assert scores["readable"] == pytest.approx(0.75)
    assert scores["accuracy"] == pytest.approx(0.5)
    assert scores["accuracy_if_readable"] == pytest.approx(2 / 3)
    assert evaluate.score_generations([], [])["n"] == 0
    with pytest.raises(ValueError):
        evaluate.score_generations(outputs, expected[:2])
    # An expected answer that is not the full line cannot be scored against.
    with pytest.raises(ValueError, match="'positive'"):
        evaluate.score_generations(["sentiment: positive"] * 2, ["sentiment: positive", "positive"])


def test_disagreements():
    texts = ["a" * 300, "b", "c", "d"]
    y = [1, 0, 1, 0]
    model_a = [1, 0, 0, 0]
    model_b = [0, 1, 0, 0]
    table = evaluate.disagreements(texts, y, model_a, model_b, max_chars=10)
    assert table["review"].tolist() == ["a" * 10 + "...", "b"]
    assert len(evaluate.disagreements(texts, y, model_b, model_a)) == 0
    assert len(evaluate.disagreements(texts, y, model_a, model_b, n=1)) == 1


# Trainers


def test_train_classifier_one_step(tmp_path, tokenizer, frame):
    from dskit.finetune import classifier

    model = _tiny_classifier()
    before = model.classifier.weight.detach().clone()
    config = {
        "BASE_MODEL": "tiny", "MAX_LENGTH": 16, "EPOCHS": 1, "BATCH_SIZE": 32,
        "MAX_STEPS": 1, "OUTPUT_DIR": str(tmp_path / "clf"), "DEVICE": "cpu",
    }  # fmt: skip
    run = classifier.train_classifier(
        config, frame, frame.head(16), model=model, tokenizer=tokenizer
    )
    assert run.trainer.state.global_step == 1
    # DEVICE reaches the trainer, which would move the model to a GPU on its own.
    assert run.trainer.args.use_cpu and not run.trainer.args.dataloader_pin_memory
    assert not torch.equal(before, run.model.classifier.weight.detach())
    assert "val_f1" in run.history.columns
    assert (tmp_path / "clf" / "config.json").exists()
    assert not (tmp_path / "clf" / "checkpoints").exists()
    predictions = classifier.predict_classifier(run.model, tokenizer, frame["text"], max_length=16)
    scores = predictions["score"]
    assert predictions["label"].shape == (len(frame),) and np.all((scores >= 0) & (scores <= 1))
    loaded, _ = classifier.load_trained_classifier(str(tmp_path / "clf"))
    assert loaded.config.num_labels == 2


def test_train_classifier_removes_checkpoints_when_training_fails(
    tmp_path, tokenizer, frame, monkeypatch
):
    from transformers import Trainer

    from dskit.finetune import classifier

    def fail(self, *args, **kwargs):
        folder = tmp_path / "clf" / "checkpoints"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "half-written").write_text("x")
        raise RuntimeError("stopped")

    monkeypatch.setattr(Trainer, "train", fail)
    config = {"BASE_MODEL": "tiny", "MAX_LENGTH": 16, "OUTPUT_DIR": str(tmp_path / "clf")}
    with pytest.raises(RuntimeError, match="stopped"):
        classifier.train_classifier(
            config, frame, frame.head(16), model=_tiny_classifier(), tokenizer=tokenizer
        )
    assert not (tmp_path / "clf" / "checkpoints").exists()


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
    named = list(model.named_parameters())
    trainable = [name for name, param in named if param.requires_grad]
    assert trainable and all("lora_" in name for name in trainable)
    summary = lora.trainable_summary(model)
    assert 0 < summary["trainable_share"] < 1

    adapter_before = {name: param.detach().clone() for name, param in named if param.requires_grad}
    frozen_before = {
        name: param.detach().clone() for name, param in named if not param.requires_grad
    }
    pairs = pd.DataFrame(
        {"prompt": _random_texts(16, seed=1), "response": ["w1 w2"] * 8 + ["w3 w4"] * 8}
    )
    config = {
        "BASE_MODEL": "tiny", "MAX_LENGTH": 48, "EPOCHS": 1, "BATCH_SIZE": 16, "MAX_STEPS": 1,
        "LEARNING_RATE": 1e-2, "OUTPUT_DIR": str(tmp_path / "adapter"), "DEVICE": "cpu",
    }  # fmt: skip
    model.config.use_cache = True
    tokenizer.padding_side = "left"
    run = lora.train_lora(config, pairs, model=model, tokenizer=tokenizer)
    assert run.trainer.state.global_step == 1
    assert run.trainer.args.use_cpu and not run.trainer.args.dataloader_pin_memory
    # The two settings training changes are back as they were.
    assert model.config.use_cache is True and tokenizer.padding_side == "left"
    params = dict(run.model.named_parameters())
    assert any(
        not torch.equal(adapter_before[name], params[name].detach()) for name in adapter_before
    )
    assert all(torch.equal(frozen_before[name], params[name].detach()) for name in frozen_before)
    saved = {path.name for path in (tmp_path / "adapter").iterdir()}
    assert "adapter_config.json" in saved
    assert not any(name.startswith("model") for name in saved)  # no full base weights
    answers = lora.generate(run.model, tokenizer, ["w5 w6", "w7"], max_length=48, max_new_tokens=3)
    assert len(answers) == 2 and all(isinstance(answer, str) for answer in answers)


def test_a_short_lora_run_still_logs_its_loss(tmp_path, tokenizer):
    from dskit.finetune import lora

    # 100 steps in a full epoch, cut to 2: logging must follow the 2, not the 100.
    pairs = pd.DataFrame({"prompt": _random_texts(200, seed=2), "response": ["w1 w2"] * 200})
    config = {
        "BASE_MODEL": "tiny", "MAX_LENGTH": 48, "EPOCHS": 1, "BATCH_SIZE": 2, "MAX_STEPS": 2,
        "LORA_RANK": 2, "SAVE": False, "OUTPUT_DIR": str(tmp_path / "adapter"),
    }  # fmt: skip
    run = lora.train_lora(config, pairs, model=_tiny_causal_lm(), tokenizer=tokenizer)
    assert run.trainer.state.global_step == 2
    assert run.trainer.args.logging_steps == 1 and run.trainer.args.warmup_steps == 0
    assert len(run.history) == 2


def test_attach_lora_passes_a_string_of_target_modules_through():
    from dskit.finetune import lora

    model = lora.attach_lora(_tiny_causal_lm(), rank=2, target_modules="all-linear")
    # peft reads the string itself: every linear layer gets an adapter, not only attention.
    assert any("mlp" in name for name in model.peft_config["default"].target_modules)
    assert lora.trainable_summary(model)["trainable"] > 0


def test_load_helpers_from_local_folders(tmp_path, tokenizer):
    from dskit.finetune import classifier, lora

    base = tmp_path / "base"
    _tiny_causal_lm().save_pretrained(base)
    tokenizer.save_pretrained(base)
    model, loaded_tokenizer = lora.load_causal_lm(str(base))
    assert loaded_tokenizer.pad_token is not None and model.dtype == torch.float32
    adapter = tmp_path / "adapter"
    lora.attach_lora(model, rank=2).save_pretrained(adapter)
    with_adapter, _ = lora.load_adapter(str(base), str(adapter))
    assert hasattr(with_adapter, "peft_config")

    encoder = tmp_path / "encoder"
    _tiny_classifier().save_pretrained(encoder)
    tokenizer.save_pretrained(encoder)
    loaded_classifier, _ = classifier.load_classifier(str(encoder), ("no", "yes"))
    assert loaded_classifier.config.id2label == {0: "no", 1: "yes"}


def test_accuracy_interval_matches_wilson():
    # 80 of 100 right: the Wilson 95% interval is about 0.711 to 0.867.
    interval = evaluate.accuracy_interval([True] * 80 + [False] * 20)
    assert interval["n"] == 100
    assert interval["accuracy"] == pytest.approx(0.80)
    assert interval["low"] == pytest.approx(0.711, abs=0.002)
    assert interval["high"] == pytest.approx(0.867, abs=0.002)


def test_paired_difference_counts_only_disagreements():
    y = np.array([1] * 10)
    model_a = np.array([1] * 8 + [0] * 2)  # right on rows 0-7
    model_b = np.array([0] * 3 + [1] * 7)  # right on rows 3-9
    result = evaluate.paired_difference(y, model_a, model_b)
    assert (result["a_only"], result["b_only"]) == (3, 2)
    assert result["difference"] == pytest.approx(0.1)
    assert result["low"] < result["difference"] < result["high"]
    assert result["p_value"] == pytest.approx(1.0)
    same = evaluate.paired_difference(y, model_a, model_a)
    assert same["difference"] == 0 and same["p_value"] == 1.0
    with pytest.raises(ValueError, match="cannot be paired"):
        evaluate.paired_difference(y, model_a, model_b[:4])
    with pytest.raises(ValueError, match="empty"):
        evaluate.paired_difference([], [], [])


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
