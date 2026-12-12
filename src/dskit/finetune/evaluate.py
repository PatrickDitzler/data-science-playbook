"""Score fine-tuned models.

* :func:`classification_metrics`, :func:`confusion_table`: score predicted labels.
* :func:`parse_sentiment`, :func:`score_generations`: score generated text, which must be
  the one line ``sentiment: positive`` or ``sentiment: negative``.
* :func:`disagreements`: examples one model gets right and another gets wrong.
* :func:`accuracy_interval`, :func:`paired_difference`: how sure an accuracy, or a gap
  between two models scored on the same rows, is.
* :func:`save_metrics`: write ``metrics.json``, but only from the notebook build.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from dskit import settings

#: The required answer: exactly ``sentiment: positive`` or ``sentiment: negative``
STRICT_ANSWER_RE = re.compile(r"sentiment: (positive|negative)")
#: set to ``1`` by ``dskit.build_notebooks`` (``poe build``).
#: Only that build writes ``metrics.json``.
BUILD_ENV = "DSKIT_BUILD"
#: A readable answer: the same line, with any letter case and spacing after the colon
ANSWER_RE = re.compile(r"sentiment:\s*(positive|negative)", re.IGNORECASE)


def classification_metrics(y_true, y_pred, n_labels: int = 2) -> dict:
    """Return accuracy, precision, recall, and F1 as plain numbers.

    Labels are ``0`` to ``n_labels - 1``. Precision is the share of predicted 1s that are
    right. Recall is the share of real 1s the model finds. F1 balances the two. With more
    than two labels, each score is the plain average over all ``n_labels`` labels.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    average = "binary" if n_labels == 2 else "macro"
    options = {"labels": list(range(n_labels)), "average": average, "zero_division": 0}
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, **options)),
        "recall": float(recall_score(y_true, y_pred, **options)),
        "f1": float(f1_score(y_true, y_pred, **options)),
    }


def confusion_table(
    y_true, y_pred, names: Sequence[str] = ("negative", "positive")
) -> pd.DataFrame:
    """Return counts of actual labels (rows) against predicted labels (columns)."""
    matrix = confusion_matrix(y_true, y_pred, labels=list(range(len(names))))
    return pd.DataFrame(
        matrix,
        index=pd.Index([f"actual {name}" for name in names]),
        columns=pd.Index([f"predicted {name}" for name in names]),
    )


def parse_sentiment(text: str, *, strict: bool = False) -> str | None:
    """Return ``"positive"`` or ``"negative"`` if ``text`` is one answer line, else None.

    Spaces around the text never matter. By default, letter case and spacing after the
    colon do not matter either. ``strict=True`` accepts only the exact lowercase line.
    Anything else, such as extra lines or words, makes the answer unreadable.
    """
    pattern = STRICT_ANSWER_RE if strict else ANSWER_RE
    match = pattern.fullmatch(str(text).strip())
    return match.group(1).lower() if match else None


def exact_match(outputs: Sequence[str], expected: Sequence[str]) -> float:
    """Return the share of outputs that match the expected text, ignoring case and spaces."""
    if len(outputs) != len(expected):
        raise ValueError(
            f"outputs has {len(outputs)} items and expected has {len(expected)}, so they "
            "cannot be paired. Pass one expected answer for each output."
        )
    if not len(outputs):
        return 0.0

    def normalize(text) -> str:
        return " ".join(str(text).split()).lower()

    pairs = zip(outputs, expected, strict=True)
    return float(np.mean([normalize(output) == normalize(answer) for output, answer in pairs]))


def score_generations(outputs: Sequence[str], expected: Sequence[str]) -> dict:
    """Check generated answers for format and correctness, and return these shares.

    * ``valid_format``: share in exactly the required format (``parse_sentiment(strict=True)``);
    * ``readable``: share with an answer you can read, ignoring letter case and spacing;
    * ``accuracy``: share with the right label (an unreadable answer counts as wrong);
    * ``accuracy_if_readable``: accuracy among the readable answers only.
    """
    if len(outputs) != len(expected):
        raise ValueError(
            f"outputs has {len(outputs)} items and expected has {len(expected)}, so they "
            "cannot be paired. Pass one expected answer for each output."
        )
    if not len(outputs):
        return dict.fromkeys(
            ["valid_format", "readable", "accuracy", "accuracy_if_readable"], 0.0
        ) | {"n": 0}
    parsed = [parse_sentiment(output) for output in outputs]
    truth = [parse_sentiment(answer) for answer in expected]
    unreadable = [str(answer) for answer, label in zip(expected, truth) if label is None]
    if unreadable:
        raise ValueError(
            f"{len(unreadable)} expected answers are not a line such as 'sentiment: positive', "
            f"so no output can be scored against them. The first is {unreadable[0]!r}. "
            "Pass each expected answer as the full answer line."
        )
    strict = np.array([parse_sentiment(output, strict=True) is not None for output in outputs])
    readable = np.array([label is not None for label in parsed])
    correct = np.array(
        [
            label is not None and label == true_label
            for label, true_label in zip(parsed, truth, strict=True)
        ]
    )
    return {
        "n": len(outputs),
        "valid_format": float(strict.mean()),
        "readable": float(readable.mean()),
        "accuracy": float(correct.mean()),
        "accuracy_if_readable": float(correct[readable].mean()) if readable.any() else 0.0,
    }


def disagreements(
    texts: Sequence[str],
    y_true,
    pred_a,
    pred_b,
    *,
    n: int = 10,
    max_chars: int = 200,
    seed: int = settings.SEED,
) -> pd.DataFrame:
    """Return up to ``n`` rows where model A is right and model B is wrong.

    Swap the arguments for the reverse. Texts are cut to ``max_chars``.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    rows = np.flatnonzero((pred_a == y_true) & (pred_b != y_true))
    if len(rows) > n:
        rows = np.sort(np.random.default_rng(seed).choice(rows, n, replace=False))
    texts = list(texts)
    short = [texts[i] if len(texts[i]) <= max_chars else texts[i][:max_chars] + "..." for i in rows]
    return pd.DataFrame({"review": short, "label": y_true[rows]})


def accuracy_interval(correct, level: float = 0.95) -> dict:
    """Return accuracy with a range it probably lies in. ``correct`` has one True/False a row.

    The range is a Wilson interval: with ``level=0.95``, ranges built this way cover the
    true accuracy 95 times in 100. Unlike the simple formula, it stays inside 0 to 1.
    """
    correct = np.asarray(correct, dtype=bool)
    n, n_correct = len(correct), int(correct.sum())
    z = stats.norm.ppf(0.5 + level / 2)  # 1.96 for a 95% range
    accuracy = n_correct / n
    center = (accuracy + z**2 / (2 * n)) / (1 + z**2 / n)
    half = z * np.sqrt(accuracy * (1 - accuracy) / n + z**2 / (4 * n**2)) / (1 + z**2 / n)
    return {
        "n": n,
        "accuracy": accuracy,
        "low": float(center - half),
        "high": float(center + half),
    }


def paired_difference(y_true, pred_a, pred_b, level: float = 0.95) -> dict:
    """Return accuracy of A minus accuracy of B on the same rows, with an interval and p-value.

    Only rows where exactly one model is right carry information. ``a_only`` counts rows
    only A gets right, ``b_only`` the reverse. The interval is the usual normal one for
    paired proportions. It is too narrow when the models disagree on only a few rows, and
    it has no width at all when every one of those rows goes the same way, so read the
    p-value beside it. The p-value is the exact McNemar test (two-sided): how likely a
    split this uneven would be if the two models were equally good.
    """
    y_true, pred_a, pred_b = map(np.asarray, (y_true, pred_a, pred_b))
    n = len(y_true)
    if not len(pred_a) == len(pred_b) == n:
        raise ValueError(
            f"y_true, pred_a, and pred_b have {n}, {len(pred_a)}, and {len(pred_b)} items, "
            "so they cannot be paired. Pass one prediction from each model for every row."
        )
    if n == 0:
        raise ValueError(
            "y_true is empty, so there is no row to compare the two models on. "
            "Pass at least one row."
        )
    right_a, right_b = pred_a == y_true, pred_b == y_true
    a_only, b_only = int((right_a & ~right_b).sum()), int((~right_a & right_b).sum())
    difference = (a_only - b_only) / n
    std_error = np.sqrt((a_only + b_only) / n - difference**2) / np.sqrt(n)
    z = stats.norm.ppf(0.5 + level / 2)  # 1.96 for a 95% range
    discordant = a_only + b_only
    p_value = stats.binomtest(a_only, discordant).pvalue if discordant else 1.0
    return {
        "n": n,
        "difference": float(difference),
        "low": float(difference - z * std_error),
        "high": float(difference + z * std_error),
        "a_only": a_only,
        "b_only": b_only,
        "p_value": float(p_value),
    }


def save_metrics(metrics: dict, path: str | Path = "metrics.json") -> bool:
    """Write ``metrics`` as JSON only when the notebook build runs (``DSKIT_BUILD=1``).

    Test runs, FAST runs, and runs by hand leave the tracked file alone, so ``git status``
    stays clean. Returns True when the file was written.
    """
    if settings.FAST or os.environ.get(BUILD_ENV) != "1":
        return False
    # Keep the last published scores until the whole notebook passes its checks.
    if directory := os.environ.get("DSKIT_BUILD_DIR"):
        path = Path(directory) / Path(path).name
    Path(path).write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8", newline="\n")
    return True
