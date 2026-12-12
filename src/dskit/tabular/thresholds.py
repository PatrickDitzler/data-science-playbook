"""Choose a decision threshold, and rebalance data where one class is rare.

A classifier gives a probability. You turn it into a yes or no by picking a threshold:
"yes" when the probability is at or above it. These helpers try many thresholds,
pick one by a rule you state, and plot the trade-off.

Typical use::

    table = threshold_table(y_true, proba)          # one row per threshold
    best_threshold(table, "f1")                     # the row with the highest F1
    threshold_for_recall(table, 0.80)               # highest threshold keeping recall >= 0.80
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)
from sklearn.utils import resample

from dskit import settings
from dskit.tabular.metrics import checked_scores, to_binary

#: Thresholds tried by default: 0.05, 0.10, ..., 0.95
DEFAULT_THRESHOLDS = np.round(np.arange(0.05, 1.0, 0.05), 2)


def threshold_table(y_true, proba, thresholds=None, *, pos_label=1) -> pd.DataFrame:
    """Return counts of right and wrong answers, and scores, at each threshold.

    ``y_true`` holds the true labels. ``pos_label`` says which label means "yes".
    ``proba`` holds the predicted probability of "yes". Columns: threshold,
    tp, fp, tn, fn, precision, recall, f1, tpr, fpr, accuracy, predicted_positive_rate.
    """
    y = to_binary(y_true, pos_label)
    scores = checked_scores(proba)
    if scores.shape != y.shape or not len(y):
        raise ValueError("Pass one probability per label and at least one labeled row.")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probabilities must be between 0 and 1. Check the model output.")
    grid = DEFAULT_THRESHOLDS if thresholds is None else np.asarray(list(thresholds), dtype=float)
    if grid.ndim != 1 or not grid.size or np.isnan(grid).any():
        raise ValueError("Pass a list of thresholds with at least one number and no gaps.")

    # Count scores strictly below each cut-off. Ties belong to the flagged group.
    positive = np.sort(scores[y == 1])
    negative = np.sort(scores[y == 0])
    misses = np.searchsorted(positive, grid)
    correct_no = np.searchsorted(negative, grid)
    total = len(y)
    rows = []
    for threshold, fn, tn in zip(grid, misses.tolist(), correct_no.tolist(), strict=True):
        tp, fp = len(positive) - fn, len(negative) - tn
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / len(positive) if len(positive) else 0.0
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
        rows.append({
            "threshold": float(threshold), "tp": tp, "fp": fp, "tn": tn, "fn": fn,
            "precision": precision, "recall": recall, "f1": f1,
            "tpr": recall, "fpr": fp / len(negative) if len(negative) else 0.0,
            "accuracy": (tp + tn) / total,
            "predicted_positive_rate": (tp + fp) / total,
        })  # fmt: skip
    return pd.DataFrame(rows)


def best_threshold(table: pd.DataFrame, metric: str = "f1") -> pd.Series:
    """Return the row with the highest ``metric``. On a tie, the lowest threshold wins."""
    return table.sort_values([metric, "threshold"], ascending=[False, True]).iloc[0]


def threshold_for_recall(table: pd.DataFrame, min_recall: float) -> pd.Series:
    """Return the row with the highest threshold that still reaches ``min_recall``.

    Recall is the share of real cases found.

    A higher threshold flags fewer cases, so you get the fewest false alarms that still
    meet the target. Raises ``ValueError`` if no threshold meets it.
    """
    meeting = table[table["recall"] >= min_recall]
    if meeting.empty:
        raise ValueError(
            f"No threshold in the table reaches recall {min_recall}, so none meets the target. "
            "Add lower thresholds to the table, or lower the target."
        )
    return meeting.loc[meeting["threshold"].idxmax()]


def precision_recall_points(y_true, proba, *, pos_label=1) -> pd.DataFrame:
    """Return precision and recall at every possible threshold, for plotting."""
    precision, recall, thresholds = precision_recall_curve(
        to_binary(y_true, pos_label), np.asarray(proba)
    )
    # The last pair has no threshold. It is the "predict nothing" end of the curve.
    return pd.DataFrame(
        {"threshold": np.append(thresholds, np.nan), "precision": precision, "recall": recall}
    )


def ranking_scores(y_true, proba, *, pos_label=1) -> dict:
    """Return scores that cover all thresholds at once: ROC AUC and average precision.

    Both run from 0 to 1, and higher means the model ranks real cases above the rest.
    """
    y = to_binary(y_true, pos_label)
    return {
        "roc_auc": float(roc_auc_score(y, proba)),
        "average_precision": float(average_precision_score(y, proba)),
        "positive_rate": float(y.mean()),
    }


def roc_plot(curves: dict, *, y_true=None, pos_label=1, title: str = "ROC curve", ax=None):
    """Draw ROC curves on one chart and return the axes.

    ``curves`` maps a label to an ``(fpr, tpr)`` pair or to probabilities. For
    probabilities, pass ``y_true`` too. The curve then has a point at every distinct
    probability, so it stays exact when the probabilities bunch near 0.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.5))
    for label, value in curves.items():
        if isinstance(value, tuple):
            fpr, tpr = value
        else:
            fpr, tpr, _ = roc_curve(to_binary(y_true, pos_label), np.asarray(value))
        ax.plot(fpr, tpr, label=label, linewidth=2)
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1, label="chance")
    ax.set_xlabel("False-positive rate")
    ax.set_ylabel("True-positive rate (recall)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="lower right")
    return ax


def precision_recall_plot(curves: dict, *, y_true, pos_label=1, title="Precision-recall curve",
                          ax=None):  # fmt: skip
    """Draw precision-recall curves on one chart and return the axes.

    ``curves`` maps a label to probabilities.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5.5))
    for label, proba in curves.items():
        points = precision_recall_points(y_true, proba, pos_label=pos_label)
        ax.plot(points["recall"], points["precision"], label=label, linewidth=2)
    base_rate = to_binary(y_true, pos_label).mean()
    ax.axhline(base_rate, color="gray", linestyle="--", linewidth=1, label="base rate")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="upper right")
    return ax


def sweep_plot(table: pd.DataFrame, metrics=("precision", "recall", "f1"), *, marker=None,
               title: str = "Metrics by threshold", ax=None):  # fmt: skip
    """Plot each score against the threshold and return the axes.

    ``marker`` adds a vertical line at that threshold.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    for metric in metrics:
        ax.plot(table["threshold"], table[metric], label=metric, linewidth=2)
    if marker is not None:
        ax.axvline(marker, color="black", linestyle=":", linewidth=1.5, label=f"t = {marker:.2f}")
    ax.set_xlabel("Decision threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.02)
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.legend(loc="best")
    return ax


def upsample_minority(X: pd.DataFrame, y: pd.Series, *, random_state: int = settings.SEED):
    """Return X and y with extra copies of random rows of each rarer class until counts match.

    Every original row is kept. A rarer class also gets copies of its own rows, drawn at
    random, to reach the largest class's count. Returns ``(X_resampled, y_resampled)``
    with a fresh index. Classes that already have the largest count are kept as they
    are, so balanced input comes back unchanged. Use it on training data only.
    Validation and test sets must keep the real class balance.
    """
    counts = y.value_counts()
    target = int(counts.max())
    X_parts, y_parts = [], []
    for i, (label, count) in enumerate(counts.items()):
        X_class, y_class = X[y == label], y[y == label]
        X_parts.append(X_class)
        y_parts.append(y_class)
        if count < target:
            # A different seed per class, so two classes do not copy the same row positions
            X_extra, y_extra = resample(
                X_class, y_class, replace=True, n_samples=target - count,
                random_state=None if random_state is None else random_state + i,
            )  # fmt: skip
            X_parts.append(X_extra)
            y_parts.append(y_extra)
    return pd.concat(X_parts, ignore_index=True), pd.concat(y_parts, ignore_index=True)


def balanced_weights(y) -> np.ndarray:
    """Return a weight per row that gives rare classes more say, like ``class_weight="balanced"``."""

    y = np.asarray(y)
    classes, counts = np.unique(y, return_counts=True)
    weights = (len(y) / (len(classes) * counts)).tolist()
    lookup = dict(zip(classes.tolist(), weights, strict=True))
    return np.array([lookup[label] for label in y.tolist()])
