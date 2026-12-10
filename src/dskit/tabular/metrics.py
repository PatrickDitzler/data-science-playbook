"""Scores that tell you how good a model is.

The regression scores come from scikit-learn. The classification scores are written
by hand on plain Python lists, so you can see the arithmetic behind each number.
Unit tests check them against scikit-learn. They expect labels coded 0 and 1.
Use :func:`to_binary` to convert text labels first.
"""

from __future__ import annotations

import numpy as np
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
    """Return 1 where ``labels == pos_label``, else 0, as an integer NumPy array."""
    return (np.asarray(labels) == pos_label).astype(int)


def _as_list(values) -> list:
    # Plain lists, so a pandas index never changes what ``values[i]`` means
    return np.asarray(values).tolist()


def _ratio(numerator, denominator) -> float:
    # Report 0.0 instead of dividing by zero, as scikit-learn does
    return numerator / denominator if denominator else 0.0


def apply_threshold(scores, threshold):
    """Return 1 where the score is at or above ``threshold``, else 0, as a plain list."""
    return [int(score >= threshold) for score in _as_list(scores)]


def confusion_counts(y_true, y_pred) -> dict:
    """Count hits (tp), false alarms (fp), misses (fn), and correct rejections (tn)."""
    pairs = list(zip(_as_list(y_true), _as_list(y_pred), strict=True))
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


def roc_points(y_true, scores, thresholds) -> tuple[list, list]:
    """Return false- and true-positive rates at each threshold, as ``(fpr, tpr)``."""
    fpr, tpr = [], []
    for threshold in thresholds:
        counts = confusion_counts(y_true, apply_threshold(scores, threshold))
        fpr.append(_ratio(counts["fp"], counts["fp"] + counts["tn"]))
        tpr.append(_ratio(counts["tp"], counts["tp"] + counts["fn"]))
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
