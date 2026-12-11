"""Offline tests for dskit.llm. A fake endpoint and a tiny random model; nothing downloads."""

from __future__ import annotations

import io
import json

import pandas as pd
import pytest

from dskit import llm


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("positive", "positive"),
        ("Negative", "negative"),
        ("  POSITIVE. ", "positive"),
        ('"negative"', "negative"),
        ("**positive**", "positive"),
        ("This movie review is negative", None),
        ("positive negative", None),
        ("neutral", None),
        ("", None),
    ],
)
def test_parse_label(answer, expected):
    assert llm.parse_label(answer) == expected


def test_parse_label_and_score_answers_take_labels_with_capitals():
    labels = ("Spam", "Ham")
    assert llm.parse_label("spam.", labels) == "Spam"
    assert llm.parse_label("HAM", labels) == "Ham"
    assert llm.parse_label("positive", labels) is None
    score = llm.score_answers(["spam", "Ham", "eggs"], ["Spam", "Spam", "Ham"], labels)
    assert score["format_failures"] == 1
    assert score["accuracy"] == pytest.approx(1 / 3)


def test_score_answers_counts_format_failures_as_wrong():
    answers = ["positive", "Negative", "The review is positive", "negative"]
    truth = ["positive", "positive", "positive", "negative"]
    score = llm.score_answers(answers, truth)
    assert score["format_failures"] == 1
    assert score["accuracy"] == pytest.approx(0.5)
    assert score["accuracy_if_well_formed"] == pytest.approx(2 / 3)
    with pytest.raises(ValueError, match="cannot be paired"):
        llm.score_answers(answers, truth[:2])


def test_build_eval_set_is_balanced_short_and_repeatable():
    rows = 400
    reviews = pd.DataFrame(
        {
            "text": ["x" * (100 + 10 * (i % 30)) for i in range(rows)],
            "label": [i % 2 for i in range(rows)],
            "split": ["test" if i % 4 else "train" for i in range(rows)],
        }
    )
    first = llm.build_eval_set(reviews, n=20, max_chars=300)
    assert len(first) == 20
    assert first["label"].value_counts().to_dict() == {"negative": 10, "positive": 10}
    assert first["text"].str.len().max() <= 300
    assert first["id"].is_monotonic_increasing
    assert first.equals(llm.build_eval_set(reviews, n=20, max_chars=300))


def test_endpoint_settings(monkeypatch):
    for name in ("DSKIT_LLM_BASE_URL", "DSKIT_LLM_MODEL", "DSKIT_LLM_API_KEY"):
        monkeypatch.delenv(name, raising=False)
    assert llm.endpoint() is None
    assert llm.describe().endswith("(local)")
    monkeypatch.setenv("DSKIT_LLM_BASE_URL", "http://localhost:8000/v1/")
    with pytest.raises(ValueError, match="DSKIT_LLM_MODEL"):
        llm.endpoint()
    monkeypatch.setenv("DSKIT_LLM_MODEL", "some-model")
    found = llm.endpoint()
    assert found == {"base_url": "http://localhost:8000/v1", "model": "some-model", "api_key": None}
    assert "localhost" not in llm.describe()


def test_ask_sends_one_chat_request_per_prompt(monkeypatch):
    sent = []

    def fake_urlopen(request, timeout):
        sent.append((request.full_url, request.headers, json.loads(request.data)))
        reply = {"choices": [{"message": {"content": " Positive "}}]}
        return io.BytesIO(json.dumps(reply).encode("utf-8"))

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setenv("DSKIT_LLM_BASE_URL", "http://localhost:8000/v1")
    monkeypatch.setenv("DSKIT_LLM_MODEL", "some-model")
    monkeypatch.setenv("DSKIT_LLM_API_KEY", "test-key")
    assert llm.ask(["a", "b"]) == ["Positive", "Positive"]
    url, headers, body = sent[0]
    assert url == "http://localhost:8000/v1/chat/completions"
    assert headers["Authorization"] == "Bearer test-key"
    assert body["temperature"] == 0
    assert body["messages"] == [{"role": "user", "content": "a"}]
    assert body["max_tokens"] == 5
    llm.ask(["c"], max_new_tokens=60, device="cpu")
    assert sent[-1][2]["max_tokens"] == 60


def test_ask_local_runs_a_tiny_model(monkeypatch):
    pytest.importorskip("torch", reason="needs the optional 'finetune' group")
    pytest.importorskip("transformers", reason="needs the optional 'finetune' group")
    from tests.unit.test_finetune import _tiny_causal_lm, _tiny_tokenizer

    monkeypatch.delenv("DSKIT_LLM_BASE_URL", raising=False)
    answers = llm.ask(
        ["w1 w2 w3", "w4 w5"],
        model=_tiny_causal_lm(),
        tokenizer=_tiny_tokenizer(),
        max_new_tokens=3,
        max_length=48,
    )
    assert len(answers) == 2
    assert all(isinstance(answer, str) for answer in answers)
