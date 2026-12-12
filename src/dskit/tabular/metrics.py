"""Scores that tell you how good a model is.

The regression scores come from scikit-learn. The classification scores are written
by hand so you can see the arithmetic behind each number.
Unit tests check them against scikit-learn. They expect labels coded 0 and 1.
Use :func:`to_binary` to convert text labels first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


def regression_report(y_true, y_pred) -> dict:
    """Return three regression scores in one dictionary.

    MAE (mean absolute error) is the average miss, in the target's own units. RMSE (root
    mean squared error) is similar but punishes big misses more. R-squared is the share of
    the ups and downs in the target that the model explains: 1 is perfect, 0 is no better
    than always guessing the average.
    """
    return {
        "RMSE": float(root_mean_squared_error(y_true, y_pred)),
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "R2": float(r2_score(y_true, y_pred)),
    }


# Yes/no (binary) classification scores, written by hand


def to_binary(labels, pos_label=1) -> np.ndarray:
    """Return 1 where ``labels == pos_label``, else 0, as an integer NumPy array.

    Raises ``ValueError`` for a missing label, and when ``pos_label`` is not among text
    or other labels, since every row would then count as "no".
    """
    labels = np.asarray(labels)
    n_missing = int(pd.isna(pd.Series(labels.ravel(), dtype=object)).sum())
    if n_missing:
        raise ValueError(
            f"{n_missing} labels are missing, so they are neither yes nor no. "
            "Drop those rows, or fill them in, before converting."
        )
    flags = labels == pos_label
    already_coded = pos_label in (0, 1) and all(value in (0, 1) for value in labels.tolist())
    if labels.size and not flags.any() and not already_coded:
        seen = sorted({repr(value) for value in labels.ravel().tolist()})[:5]
        raise ValueError(
            f"pos_label is {pos_label!r}, which is not among the labels ({', '.join(seen)}), "
            "so every row would count as no. Pass the label that means yes, spelled as in the data."
        )
    return flags.astype(int)


def _as_list(values) -> list:
    # Plain lists, so a pandas index never changes what ``values[i]`` means
    return np.asarray(values).tolist()


def _ratio(numerator, denominator) -> float:
    # Report 0.0 instead of dividing by zero, as scikit-learn does
    return numerator / denominator if denominator else 0.0


def checked_scores(scores) -> np.ndarray:
    """Require one finite score per row so a missing prediction never counts as a no."""
    values = np.asarray(scores, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("Each row needs one finite score. Check for gaps or extra columns.")
    return values


def apply_threshold(scores, threshold):
    """Return 1 where the score is at or above ``threshold``, else 0, as a plain list."""
    if np.isnan(threshold):
        raise ValueError("The threshold is missing. Choose a number to compare scores with.")
    return (checked_scores(scores) >= threshold).astype(int).tolist()


def confusion_counts(y_true, y_pred) -> dict:
    """Count hits (tp), false alarms (fp), misses (fn), and correct rejections (tn).

    Both inputs must be coded 0 and 1. Any other value raises ``ValueError``.
    """
    truths, guesses = _as_list(y_true), _as_list(y_pred)
    pairs = list(zip(truths, guesses, strict=True))
    other = {repr(value) for value in set(truths) | set(guesses) if value not in (0, 1)}
    if other:
        raise ValueError(
            f"Labels must be coded 0 and 1, but found {', '.join(sorted(other)[:5])}. "
            "A row with another value would be left out of every count. "
            "Convert the labels with to_binary first."
        )
    return {
        "tp": sum(1 for truth, guess in pairs if truth == 1 and guess == 1),
        "fp": sum(1 for truth, guess in pairs if truth == 0 and guess == 1),
        "fn": sum(1 for truth, guess in pairs if truth == 1 and guess == 0),
        "tn": sum(1 for truth, guess in pairs if truth == 0 and guess == 0),
    }


def confusion_array(y_true, y_pred) -> np.ndarray:
    """Return the same counts as a 2x2 grid, like scikit-learn: ``[[tn, fp], [fn, tp]]``."""
    counts = confusion_counts(y_true, y_pred)
    return np.array([[counts["tn"], counts["fp"]], [counts["fn"], counts["tp"]]])


def accuracy(y_true, y_pred) -> float:
    """Return the share of predictions that match the true labels."""
    counts = confusion_counts(y_true, y_pred)
    return _ratio(counts["tp"] + counts["tn"], sum(counts.values()))


def precision_and_recall(y_true, y_pred) -> tuple[float, float]:
    """Return precision and recall for the "yes" class (0.0 when they cannot be computed).

    Precision: share of "yes" predictions that are right. Recall: share of real cases found.
    """
    counts = confusion_counts(y_true, y_pred)
    precision = _ratio(counts["tp"], counts["tp"] + counts["fp"])
    recall = _ratio(counts["tp"], counts["tp"] + counts["fn"])
    return precision, recall


def f_score(y_true, y_pred, beta=1.0) -> float:
    """Return one score that blends precision and recall.

    ``beta > 1`` favors recall. ``beta < 1`` favors precision. ``beta = 1`` gives F1.
    """
    precision, recall = precision_and_recall(y_true, y_pred)
    weight = beta * beta
    return _ratio((1 + weight) * precision * recall, weight * precision + recall)


def threshold_counts(labels, scores, thresholds, *, probabilities=False):
    """Yield cut-off, hits, false alarms, correct rejections, and misses in the given order."""
    labels = np.asarray(labels)
    if not np.isin(labels, [0, 1]).all():
        raise ValueError("Labels must be coded 0 and 1. Convert the labels with to_binary first.")
    scores = checked_scores(scores)
    if probabilities and np.any((scores < 0) | (scores > 1)):
        raise ValueError("Probabilities must be between 0 and 1. Check the model output.")
    if scores.shape != labels.shape or not len(labels):
        raise ValueError("Pass one score per label and at least one labeled row.")
    grid = np.asarray(list(thresholds), dtype=float)
    if grid.ndim != 1 or not grid.size or np.isnan(grid).any():
        raise ValueError("Pass a list of thresholds with at least one number and no gaps.")
    # Count scores strictly below each cut-off. Ties belong to the flagged group.
    positive = np.sort(scores[labels == 1])
    negative = np.sort(scores[labels == 0])
    misses = np.searchsorted(positive, grid)
    correct_no = np.searchsorted(negative, grid)
    for threshold, fn, tn in zip(grid, misses.tolist(), correct_no.tolist(), strict=True):
        yield float(threshold), len(positive) - fn, len(negative) - tn, tn, fn


def roc_points(y_true, scores, thresholds) -> tuple[list, list]:
    """Return false- and true-positive rates at each threshold, as ``(fpr, tpr)``."""
    fpr, tpr = [], []
    for _, tp, fp, tn, fn in threshold_counts(y_true, scores, thresholds):
        fpr.append(_ratio(fp, fp + tn))
        tpr.append(_ratio(tp, tp + fn))
    return fpr, tpr


def auc_from_points(fpr, tpr) -> float:
    """Return the area under the ROC curve (AUC) from its points. 1.0 is perfect, 0.5 guessing.

    The ROC curve plots the share of real cases found against the share of false alarms,
    one point per threshold.

    The corners (0, 0) and (1, 1) are added and the points sorted, so you can pass
    thresholds in any order.
    """
    points = sorted({*zip(fpr, tpr, strict=True), (0.0, 0.0), (1.0, 1.0)})
    fpr_sorted = np.array([point[0] for point in points], dtype=float)
    tpr_sorted = np.array([point[1] for point in points], dtype=float)
    return float(np.trapezoid(tpr_sorted, fpr_sorted))


def classification_summary(y_true, y_pred) -> dict:
    """Return accuracy, recall, specificity, precision, and F1 in one dictionary.

    Recall is also called sensitivity, and its key here is ``"sensitivity"``.
    """
    counts = confusion_counts(y_true, y_pred)
    precision, recall = precision_and_recall(y_true, y_pred)
    return {
        "accuracy": accuracy(y_true, y_pred),
        "sensitivity": recall,
        "specificity": _ratio(counts["tn"], counts["tn"] + counts["fp"]),
        "precision": precision,
        "F1": f_score(y_true, y_pred),
    }
