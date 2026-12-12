"""Find unusual rows in a table with no labels, and check the flags.

* :func:`forest_scores`: how odd each row looks to an isolation forest.
* :func:`fit_pca`, :func:`rebuild_error`: how badly PCA rebuilds each row.
* :func:`flag_top`: flag the highest-scoring share of rows.
* :func:`flag_table`: how many rows each share flags, and, with labels, how many are real.
* :func:`check_methods`: with a small labeled set, which method finds more.
* :func:`unusual_columns`: the columns that make each flagged row unusual, to check by hand.

Every score here is "higher means more unusual".
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.metrics import average_precision_score

from dskit import settings


def anomaly_inputs(
    frame: pd.DataFrame, ignore: list[str], check_column: str | None, check_value
) -> tuple[pd.DataFrame, np.ndarray | None]:
    """Keep check labels out of the inputs even when the user leaves them out of IGNORE."""
    if (check_column is None) != (check_value is None):
        raise ValueError("Set CHECK_COLUMN and CHECK_VALUE together, or set both to None.")
    excluded = set(ignore)
    labels = None
    if check_column is not None:
        if check_column not in frame or frame[check_column].isna().any():
            raise ValueError(
                "CHECK_COLUMN is absent or incomplete. Check the labels before scoring."
            )
        labels = frame[check_column].eq(check_value).to_numpy(dtype=int)
        excluded.add(check_column)
    return frame.drop(columns=list(excluded)).select_dtypes("number"), labels


def forest_scores(train, X=None, n_trees: int = 200, random_state: int = settings.SEED):
    """Fit an isolation forest on ``train`` and score ``X`` (``train`` itself if None).

    An isolation forest splits the rows at random again and again. An unusual row ends up
    alone after only a few splits, so a short average path means a high score.
    """
    forest = IsolationForest(n_estimators=n_trees, random_state=random_state).fit(train)
    return -forest.score_samples(train if X is None else X)


def fit_pca(train, variance: float = 0.9, random_state: int = settings.SEED) -> PCA:
    """Fit PCA keeping enough directions to hold ``variance`` of the spread in ``train``.

    Pass scaled columns. On raw columns the one with the largest numbers takes over
    every direction.
    """
    return PCA(n_components=variance, random_state=random_state).fit(train)


def rebuild_error(X, rebuilt) -> np.ndarray:
    """Return the mean squared gap between each row and its rebuilt copy.

    A model that learned what typical rows look like rebuilds them well, so a large error
    marks a row that does not fit the pattern. Use it with PCA or an autoencoder:
    ``rebuild_error(X, pca.inverse_transform(pca.transform(X)))``.
    """
    X, rebuilt = np.asarray(X, dtype=float), np.asarray(rebuilt, dtype=float)
    if X.shape != rebuilt.shape:
        raise ValueError(f"X has shape {X.shape} but rebuilt has {rebuilt.shape}; they must match")
    return ((X - rebuilt) ** 2).mean(axis=1)


def flag_top(scores, share: float) -> tuple[np.ndarray, float]:
    """Flag the ``share`` of rows with the highest scores. Return the flags and the cutoff.

    Ties at the cutoff are all flagged, so slightly more than ``share`` can be flagged.
    """
    if not 0 < share < 1:
        raise ValueError(f"share is {share}; pass a share between 0 and 1, such as 0.01")
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not scores.size or not np.isfinite(scores).all():
        raise ValueError("Pass one finite score per row. Check for missing or infinite scores.")
    cutoff = float(np.quantile(scores, 1 - share))
    return scores >= cutoff, cutoff


def flag_table(scores, shares, labels=None) -> pd.DataFrame:
    """For each share to flag: the cutoff, the rows flagged, and, with labels, how many are real.

    ``labels`` (optional) is 1 for a known anomaly and 0 otherwise. Use it only to check
    the flags, never to choose them.
    """
    rows = []
    for share in shares:
        flags, cutoff = flag_top(scores, share)
        row = {"share flagged": share, "cutoff score": cutoff, "rows flagged": int(flags.sum())}
        if labels is not None:
            labels = np.asarray(labels).astype(int)
            found = int(labels[flags].sum())
            row["known anomalies flagged"] = found
            row["precision"] = found / max(int(flags.sum()), 1)
            row["recall"] = found / max(int(labels.sum()), 1)
        rows.append(row)
    return pd.DataFrame(rows)


def check_methods(labels, scores: dict) -> pd.DataFrame:
    """Compare methods on a labeled check set: how many known anomalies each finds.

    ``found in top k`` counts the known anomalies among the k highest scores, where k is
    the number of known anomalies, so a perfect method finds all k. Average precision sums
    up the whole ranking: 1 is perfect, and the share of anomalies is what random order
    gets. Rows with equal scores are ranked in the order given, so ``found in top k``
    means little for a method that gives many rows the same score.
    """
    labels = np.asarray(labels).astype(int)
    k = int(labels.sum())
    rows = []
    for name, method_scores in scores.items():
        top = np.argsort(-np.asarray(method_scores, dtype=float), kind="stable")[:k]
        rows.append(
            {
                "method": name,
                f"found in top {k}": int(labels[top].sum()),
                "average precision": average_precision_score(labels, method_scores),
            }
        )
    rows.append({"method": "random order", f"found in top {k}": k * k / len(labels),
                 "average precision": labels.mean()})  # fmt: skip
    return pd.DataFrame(rows).set_index("method")


def unusual_columns(frame: pd.DataFrame, rows, reference: pd.DataFrame, top: int = 3):
    """For each of ``rows``, the ``top`` columns furthest from typical, to check by hand.

    Distance is a robust z-score: the gap from the reference median, in units of the
    reference spread. The spread is the interquartile range divided by 1.349, which
    equals the standard deviation for bell-shaped data, or the standard deviation itself
    when that range is 0. Only number columns are used. Each label in ``rows`` must
    point at one row of ``frame``.
    """
    rows = list(rows)
    if frame.index[frame.index.isin(rows)].has_duplicates:
        raise ValueError(
            "Some of the row labels asked for appear more than once in the table, so a "
            "label does not point at one row. Call reset_index(drop=True) on the table "
            "first, then pass the new labels."
        )
    numeric = reference.select_dtypes("number").columns
    median = reference[numeric].median()
    # 1.349 is the interquartile range of a bell curve with standard deviation 1.
    spread = (reference[numeric].quantile(0.75) - reference[numeric].quantile(0.25)) / 1.349
    spread = spread.where(spread > 0, reference[numeric].std()).replace(0, 1)
    if len(rows) == 0:
        return pd.DataFrame(index=pd.Index([], name="row"))
    summaries = []
    for row in rows:
        z_scores = ((frame.loc[row, numeric] - median) / spread).astype(float)
        biggest = z_scores.abs().sort_values(ascending=False).index[:top]
        summary = {"row": row}
        for i, column in enumerate(biggest):
            value = frame.loc[row, column]
            summary[f"unusual {i + 1}"] = f"{column} = {value:g} (typical {median[column]:g})"
        summaries.append(summary)
    return pd.DataFrame(summaries).set_index("row")
