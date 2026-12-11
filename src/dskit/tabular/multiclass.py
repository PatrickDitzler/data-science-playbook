"""Scores for a model that picks one of three or more classes.

* :func:`per_class_table`: precision, recall, F1, and size for each class, then the
  macro average (every class counts the same) and the weighted average (each class
  counts by its size).
* :func:`confused_pairs`: the mix-ups the model makes most often.
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


def _labels(y_true, y_pred) -> list:
    # Every class that is real or predicted, so a class the model wrongly guesses is not lost
    both = pd.concat([pd.Series(y_true), pd.Series(y_pred)], ignore_index=True)
    return sorted(pd.unique(both))


def per_class_table(y_true, y_pred, labels=None) -> pd.DataFrame:
    """Return one row per class, then a "macro average" and a "weighted average" row.

    Recall for a class is the share of its real cases the model labels correctly.
    Precision is the share of cases labeled as that class that really are. The
    ``share`` column gives each class's share of the rows.

    A class that is only predicted, never real, gets a row too: 0 rows, recall 0, and
    precision 0. It counts in the macro average, so wrong guesses of it cost something.
    """
    labels = _labels(y_true, y_pred) if labels is None else list(labels)
    precision, recall, f1, size = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, zero_division=0
    )
    table = pd.DataFrame(
        {"precision": precision, "recall": recall, "F1": f1, "rows": size},
        index=pd.Index([str(label) for label in labels], name="class"),
    )
    table["share"] = table["rows"] / table["rows"].sum()
    scores = ["precision", "recall", "F1"]
    macro = table[scores].mean()
    weighted = table[scores].multiply(table["share"], axis=0).sum()
    total = {"rows": table["rows"].sum(), "share": 1.0}
    table.loc["macro average"] = {**macro.to_dict(), **total}
    table.loc["weighted average"] = {**weighted.to_dict(), **total}
    table["rows"] = table["rows"].astype(int)
    return table


def confused_pairs(y_true, y_pred, labels=None, top: int = 5) -> pd.DataFrame:
    """Return the ``top`` most common mix-ups: the real class, the predicted one, and counts.

    ``share of class`` is the count as a share of the real class's rows.
    """
    labels = _labels(y_true, y_pred) if labels is None else list(labels)
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    rows = [
        {"actual": str(actual), "predicted": str(predicted), "count": int(matrix[i, j]),
         "share of class": matrix[i, j] / matrix[i].sum() if matrix[i].sum() else 0.0}
        for i, actual in enumerate(labels)
        for j, predicted in enumerate(labels)
        if i != j and matrix[i, j] > 0
    ]  # fmt: skip
    columns = ["actual", "predicted", "count", "share of class"]
    table = pd.DataFrame(rows, columns=columns)
    return (
        table.sort_values("count", ascending=False, kind="stable").head(top).reset_index(drop=True)
    )
