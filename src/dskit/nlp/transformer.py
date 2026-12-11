"""Score text with a ready-made Hugging Face sentiment model, on the CPU.

Sentiment means whether a text sounds positive or negative. You need the optional
``transformers`` extra. The import happens inside each function, so importing this
module is fast and never downloads anything.
"""

from __future__ import annotations

import importlib.util
import os
import time
from collections.abc import Sequence

import numpy as np

from dskit._progress import plain_progress_bars

#: DistilBERT, a small language model, trained further on SST-2
#: movie-review sentences (Apache 2.0 license)
DEFAULT_MODEL = "distilbert/distilbert-base-uncased-finetuned-sst-2-english"


def load_sentiment_pipeline(model: str = DEFAULT_MODEL):
    """Load the sentiment model on the CPU, or return ``None`` if it cannot load.

    The first call downloads the model (about 270 MB) into the Hugging Face cache.
    """
    if importlib.util.find_spec("transformers") is None:
        print(
            "Skipping the ready-made model. It needs the 'transformers' extra. "
            "Install it with: uv sync --inexact --extra transformers"
        )
        return None
    os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
    os.environ.setdefault("HF_HUB_VERBOSITY", "error")
    try:
        plain_progress_bars()
        from transformers import pipeline

        return pipeline("text-classification", model=model, device="cpu")
    except Exception as exc:  # noqa: BLE001 - offline, library missing, or wrong model name
        print(
            f"[dskit] could not load {model}: {type(exc).__name__}: {exc}. "
            "Check the internet connection and the model name, then run it again."
        )
        return None


def predict_sentiment(
    texts: Sequence[str], pipe, *, batch_size: int = 16, positive_label: str = "POSITIVE"
) -> dict:
    """Score ``texts`` with ``pipe``, cutting each to the model's limit of 512 tokens.

    A token is a word or a piece of a word, so 512 tokens is roughly 350 to 400 words.

    Returns ``{"label": 0/1 array, "score": P(positive) array, "seconds": float}``.
    ``positive_label`` is matched without regard to letter case. The model must have two
    labels, because the score of the other label is read as ``1 - P(positive)``.
    """
    start = time.perf_counter()
    outputs = pipe(list(texts), batch_size=batch_size, truncation=True)
    seconds = time.perf_counter() - start
    positive = positive_label.upper()
    names = {output["label"].upper() for output in outputs}
    if len(names - {positive}) > 1:
        raise ValueError(
            f"the model answered with the labels {sorted(names)}, but P(positive) can only "
            f"be worked out for two labels, {positive_label!r} and one other. Use a "
            "two-label sentiment model."
        )
    labels = np.array([int(output["label"].upper() == positive) for output in outputs])
    confidence = np.array([output["score"] for output in outputs], dtype=float)
    p_positive = np.where(labels == 1, confidence, 1 - confidence)
    return {"label": labels, "score": p_positive, "seconds": seconds}
