"""Ask a chat model one short question per text, and check the answers.

The default is a small open model that runs on your own computer, with no account and
no key. To use another model instead, point three settings at any service that speaks
the OpenAI-compatible chat API (many hosted services and local servers do):

* ``DSKIT_LLM_BASE_URL``: the address that ends before ``/chat/completions``;
* ``DSKIT_LLM_MODEL``: the model name that service expects;
* ``DSKIT_LLM_API_KEY``: the key, if the service needs one. Keep it out of files.

When ``DSKIT_LLM_BASE_URL`` is empty, :func:`ask` runs the local model.
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Sequence

import pandas as pd

from dskit import settings

#: the local default: a small open chat model (Apache-2.0) that runs on a CPU
LOCAL_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"
#: the same family at a third of the size, for FAST mode
FAST_MODEL = "HuggingFaceTB/SmolLM2-135M-Instruct"
LABELS = ("negative", "positive")
_ANSWER = re.compile(r"\s*[\"'*]*\s*(\w+)\s*[\"'*]*\s*[.!]?\s*[\"'*]*\s*")


def endpoint() -> dict | None:
    """Return the endpoint settings from the environment, or None to use the local model."""
    base_url = os.environ.get("DSKIT_LLM_BASE_URL", "").strip()
    if not base_url:
        return None
    model = os.environ.get("DSKIT_LLM_MODEL", "").strip()
    if not model:
        raise ValueError(
            "DSKIT_LLM_BASE_URL is set but DSKIT_LLM_MODEL is empty, so there is no model to "
            "ask. Set DSKIT_LLM_MODEL to the model name the service expects."
        )
    return {
        "base_url": base_url.rstrip("/"),
        "model": model,
        "api_key": os.environ.get("DSKIT_LLM_API_KEY", "").strip() or None,
    }


def describe(model_id: str = LOCAL_MODEL) -> str:
    """Return one line that says which model answers, without the address or the key."""
    found = endpoint()
    if found is None:
        return f"model: {model_id} (local)"
    return f"model: {found['model']} (OpenAI-compatible endpoint)"


def ask_endpoint(
    prompts: Sequence[str],
    *,
    base_url: str,
    model: str,
    api_key: str | None = None,
    max_tokens: int = 5,
    timeout: float = 60,
) -> list[str]:
    """Return one answer per prompt from an OpenAI-compatible chat endpoint.

    Each prompt is one user message. Temperature 0 asks for the most likely answer, so
    reruns give the same answers on most services.
    """
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    answers = []
    for prompt in prompts:
        body = {
            "model": model,
            "messages": [{"role": "user", "content": str(prompt)}],
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(body).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=timeout) as response:
            reply = json.loads(response.read().decode("utf-8"))
        answers.append(str(reply["choices"][0]["message"]["content"] or "").strip())
    return answers


def load_local(model_id: str = LOCAL_MODEL):
    """Load and return a local chat model and its tokenizer, to pass to :func:`ask_local`."""
    from dskit.finetune import lora

    return lora.load_causal_lm(model_id)


def ask_local(
    prompts: Sequence[str],
    model_id: str = LOCAL_MODEL,
    *,
    device: str = "cpu",
    max_new_tokens: int = 5,
    max_length: int = 512,
    model=None,
    tokenizer=None,
) -> list[str]:
    """Return one answer per prompt from a local chat model, always the most likely one.

    Pass ``model`` and ``tokenizer`` to reuse ones already loaded. A prompt longer than
    ``max_length`` tokens is cut at the end so the answer still fits.
    """
    from dskit.finetune import lora

    if model is None or tokenizer is None:
        model, tokenizer = load_local(model_id)
    model.to(device)
    return lora.generate(
        model, tokenizer, list(prompts), max_length=max_length, max_new_tokens=max_new_tokens
    )


def ask(prompts: Sequence[str], model_id: str = LOCAL_MODEL, **local_options) -> list[str]:
    """Return one answer per prompt: from the endpoint if one is set, else locally.

    ``max_new_tokens`` caps the answer length in both places. The other options only
    apply to the local model.
    """
    found = endpoint()
    if found is None:
        return ask_local(prompts, model_id, **local_options)
    return ask_endpoint(prompts, **found, max_tokens=local_options.get("max_new_tokens", 5))


def parse_label(answer: str, labels: Sequence[str] = LABELS) -> str | None:
    """Return the label if ``answer`` is exactly one label word, else None.

    Letter case, spaces, quotes, bold marks, and one final period do not matter, and the
    label comes back spelled as in ``labels``. Each label must be one word. Anything
    else, such as a second word or a sentence, counts as a format failure.
    """
    match = _ANSWER.fullmatch(str(answer))
    if not match:
        return None
    by_lowercase = {str(label).lower(): label for label in labels}
    return by_lowercase.get(match.group(1).lower())


def score_answers(
    answers: Sequence[str], truth: Sequence[str], labels: Sequence[str] = LABELS
) -> dict:
    """Return counts and shares for answers against the true labels.

    * ``format_failures``: answers that are not exactly one label;
    * ``accuracy``: share right, where a format failure counts as wrong;
    * ``accuracy_if_well_formed``: share right among the well-formed answers only.

    ``truth`` holds labels spelled as in ``labels``.
    """
    if len(answers) != len(truth):
        raise ValueError(
            f"answers has {len(answers)} items and truth has {len(truth)}, so they cannot be "
            "paired. Pass one true label for each answer."
        )
    parsed = [parse_label(answer, labels) for answer in answers]
    well_formed = [label is not None for label in parsed]
    right = [label == true_label for label, true_label in zip(parsed, truth, strict=True)]
    n_well_formed = sum(well_formed)
    return {
        "n": len(answers),
        "format_failures": len(answers) - n_well_formed,
        "accuracy": sum(right) / len(answers) if answers else 0.0,
        "accuracy_if_well_formed": sum(right) / n_well_formed if n_well_formed else 0.0,
    }


def build_eval_set(
    reviews: pd.DataFrame,
    n: int = 100,
    *,
    max_chars: int = 1_200,
    seed: int = settings.SEED,
) -> pd.DataFrame:
    """Return ``n`` test reviews, half positive and half negative, each at most ``max_chars``.

    ``reviews`` has ``text``, ``label`` (1 positive), and ``split`` columns. The ``id`` column
    is the review's row number among the test reviews, so the set can be rebuilt and checked.
    """
    test = reviews[reviews["split"] == "test"].reset_index(drop=True)
    test = test.rename_axis("id").reset_index()
    short = test[test["text"].str.len() <= max_chars]
    parts = [short[short["label"] == label].sample(n=n // 2, random_state=seed) for label in (0, 1)]
    chosen = pd.concat(parts).sort_values("id").reset_index(drop=True)
    return chosen.assign(label=chosen["label"].map(dict(enumerate(LABELS))))[
        ["id", "label", "text"]
    ]
