from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn import metrics as sk_metrics
from sklearn.linear_model import LogisticRegression

from dskit.data import synthetic
from dskit.tabular import metrics, thresholds


@pytest.fixture
def scored():
    """True 0/1 labels and predicted probabilities from a logistic model on fake census data."""
    df = synthetic.make("adult_income", n=200)
    X = df[["age", "education_num", "hours_per_week", "capital_gain"]].to_numpy(float)
    y = metrics.to_binary(df["class"], ">50K")
    proba = LogisticRegression(max_iter=2000).fit(X, y).predict_proba(X)[:, 1]
    return y, proba


# A small worked example, checked by hand:
#   truth  = [0,   1,   1,    0,    1,   0  ]
#   scores = [0.2, 0.7, 0.45, 0.55, 0.9, 0.1]
# At t = 0.5 the predictions are [0, 1, 0, 1, 1, 0], so
#   tp = 2 (0.7, 0.9), fp = 1 (0.55), fn = 1 (0.45), tn = 2 (0.2, 0.1).
#   accuracy 4/6, precision 2/3, recall 2/3, F1 2/3, FPR 1/3.
# At t = 0.3, 0.45 joins: tp 3, fp 1, so TPR 3/3 and FPR 1/3.
# At t = 0.8 only 0.9 is flagged: tp 1, fp 0, so TPR 1/3 and FPR 0.
TRUTH = [0, 1, 1, 0, 1, 0]
SCORES = [0.2, 0.7, 0.45, 0.55, 0.9, 0.1]


def test_to_binary_and_apply_threshold():
    assert metrics.to_binary(["a", "b", "a"], "a").tolist() == [1, 0, 1]
    assert metrics.apply_threshold([0.2, 0.5, 0.9], 0.5) == [0, 1, 1]
    # works on pandas objects with a shuffled index (position, not label, matters)
    shuffled = pd.Series([0.9, 0.1], index=[5, 0])
    assert metrics.apply_threshold(shuffled, 0.5) == [1, 0]


def test_worked_example_by_hand():
    flags = metrics.apply_threshold(SCORES, 0.5)
    assert flags == [0, 1, 0, 1, 1, 0]
    assert metrics.confusion_counts(TRUTH, flags) == {"tp": 2, "fp": 1, "fn": 1, "tn": 2}
    assert np.isclose(metrics.accuracy(TRUTH, flags), 4 / 6)
    assert np.allclose(metrics.precision_and_recall(TRUTH, flags), (2 / 3, 2 / 3))
    assert np.isclose(metrics.f_score(TRUTH, flags), 2 / 3)
    fpr, tpr = metrics.roc_points(TRUTH, SCORES, [0.3, 0.5, 0.8])
    assert np.allclose(fpr, [1 / 3, 1 / 3, 0.0])
    assert np.allclose(tpr, [1.0, 2 / 3, 1 / 3])


def test_pointwise_metrics_match_sklearn(scored):
    y, proba = scored
    for threshold in (0.2, 0.5, 0.7):
        flags = metrics.apply_threshold(proba, threshold)
        assert np.isclose(metrics.accuracy(y, flags), sk_metrics.accuracy_score(y, flags))
        tn, fp, fn, tp = sk_metrics.confusion_matrix(y, flags, labels=[0, 1]).ravel()
        assert metrics.confusion_counts(y, flags) == {"tp": tp, "fp": fp, "fn": fn, "tn": tn}
        assert np.array_equal(
            metrics.confusion_array(y, flags), sk_metrics.confusion_matrix(y, flags)
        )
        precision, recall = metrics.precision_and_recall(y, flags)
        assert np.isclose(precision, sk_metrics.precision_score(y, flags, zero_division=0))
        assert np.isclose(recall, sk_metrics.recall_score(y, flags))
        for beta in (0.5, 1, 2):
            assert np.isclose(
                metrics.f_score(y, flags, beta),
                sk_metrics.fbeta_score(y, flags, beta=beta, zero_division=0),
            )


def test_zero_division_guards():
    y = [0, 0, 1, 1]
    nothing_flagged = [0, 0, 0, 0]
    assert metrics.precision_and_recall(y, nothing_flagged) == (0.0, 0.0)
    assert metrics.f_score(y, nothing_flagged) == 0
    assert metrics.roc_points([0, 0], [0.1, 0.2], [0.5]) == ([0.0], [0.0])
    assert metrics.accuracy([], []) == 0.0
    summary = metrics.classification_summary([1, 1], [1, 1])
    assert summary["specificity"] == 0.0 and summary["sensitivity"] == 1.0


def test_roc_curve_and_auc_match_sklearn(scored):
    y, proba = scored
    sk_fpr, sk_tpr, sk_thresholds = sk_metrics.roc_curve(y, proba)
    # the same thresholds as scikit-learn (its first one is +inf: predict nothing)
    fpr, tpr = metrics.roc_points(y, proba, sk_thresholds)
    assert np.allclose(tpr, sk_tpr) and np.allclose(fpr, sk_fpr)
    assert np.isclose(metrics.auc_from_points(fpr, tpr), sk_metrics.roc_auc_score(y, proba))


def test_roc_points_accept_unbounded_scores_and_keep_cutoff_order():
    scores = [-3, 2, 2, 5]
    cutoffs = [2, np.inf, -3, 2, 5]
    fpr, tpr = metrics.roc_points([0, 0, 1, 1], scores, iter(cutoffs))
    assert fpr == [0.5, 0, 1, 0.5, 0]
    assert tpr == [1, 0, 1, 1, 0.5]
    with pytest.raises(ValueError, match="coded 0 and 1"):
        metrics.roc_points([-1, 1], [-3, 2], cutoffs)


def test_auc_adds_both_corners():
    # one point (0.5, 1.0) plus corners: triangle 0.25 then rectangle 0.5
    assert np.isclose(metrics.auc_from_points([0.5], [1.0]), 0.75)


def test_classification_summary(scored):
    y, proba = scored
    flags = metrics.apply_threshold(proba, 0.4)
    summary = metrics.classification_summary(y, flags)
    tn, fp, _, _ = sk_metrics.confusion_matrix(y, flags).ravel()
    assert np.isclose(summary["specificity"], tn / (tn + fp))
    assert np.isclose(summary["F1"], sk_metrics.f1_score(y, flags))


def test_threshold_table(scored):
    y, proba = scored
    table = thresholds.threshold_table(y, proba, [0.3, 0.5, 0.7])
    assert list(table["threshold"]) == [0.3, 0.5, 0.7]
    assert (table[["tp", "fp", "tn", "fn"]].sum(axis=1) == len(y)).all()
    row = table.iloc[1]
    flags = metrics.apply_threshold(proba, 0.5)
    assert np.isclose(row["precision"], sk_metrics.precision_score(y, flags, zero_division=0))
    assert np.isclose(row["f1"], sk_metrics.f1_score(y, flags))
    assert table["recall"].is_monotonic_decreasing

    # string labels and the default grid
    labels = np.where(y == 1, "yes", "no")
    default = thresholds.threshold_table(labels, proba, pos_label="yes")
    assert len(default) == len(thresholds.DEFAULT_THRESHOLDS)


def test_threshold_table_worked_example():
    row = thresholds.threshold_table(TRUTH, SCORES, [0.5]).iloc[0]
    # 4 of 6 right, 3 of 6 flagged, 1 of 3 negatives flagged (see the hand working above)
    assert np.allclose(
        row[["accuracy", "predicted_positive_rate", "fpr"]].astype(float), [4 / 6, 3 / 6, 1 / 3]
    )


@pytest.mark.parametrize("labels", [TRUTH, [0] * 6, [1] * 6])
def test_threshold_sweep_matches_counts_with_ties_and_unsorted_cutoffs(labels):
    scores = [0.5, 0.5, 0.9, 0.0, 1.0, 0.0]
    grid = [1.0, 0.5, 0.0, 0.5, 0.9]
    table = thresholds.threshold_table(labels, scores, iter(grid))
    assert table["threshold"].tolist() == grid
    for row in table.itertuples():
        flags = metrics.apply_threshold(scores, row.threshold)
        assert metrics.confusion_counts(labels, flags) == {
            "tp": row.tp,
            "fp": row.fp,
            "fn": row.fn,
            "tn": row.tn,
        }
        assert row.f1 == pytest.approx(metrics.f_score(labels, flags))
    tied = thresholds.threshold_table([0, 1], [0, 1], [0.9, 0.2])
    assert thresholds.best_threshold(tied)["threshold"] == 0.2


@pytest.mark.parametrize("scores", [[0.1, np.nan], [np.inf, 0.2], [[0.5], [0.6]]])
def test_missing_or_ambiguous_predictions_are_never_counted_as_no(scores):
    with pytest.raises(ValueError, match="finite score"):
        metrics.apply_threshold(scores, 0.5)
    with pytest.raises(ValueError, match="finite score"):
        thresholds.threshold_table([0, 1], scores)


def test_sweep_requires_paired_rows_probabilities_and_thresholds():
    for scores in ([], [0.1], [-0.1, 1.2]):
        with pytest.raises(ValueError):
            thresholds.threshold_table([0, 1], scores)
    for grid in ([], [0.1, np.nan]):
        with pytest.raises(ValueError, match="thresholds"):
            thresholds.threshold_table(TRUTH, SCORES, grid)


def test_threshold_pickers(scored):
    y, proba = scored
    table = thresholds.threshold_table(y, proba)
    best = thresholds.best_threshold(table, "f1")
    assert best["f1"] == table["f1"].max()
    row = thresholds.threshold_for_recall(table, 0.8)
    assert row["recall"] >= 0.8
    assert (table.loc[table["threshold"] > row["threshold"], "recall"] < 0.8).all()
    with pytest.raises(ValueError):
        thresholds.threshold_for_recall(table, 1.5)


def test_precision_recall_and_ranking(scored):
    y, proba = scored
    points = thresholds.precision_recall_points(y, proba)
    sk_precision, sk_recall, _ = sk_metrics.precision_recall_curve(y, proba)
    assert np.allclose(points["precision"], sk_precision)
    assert np.allclose(points["recall"], sk_recall)
    scores = thresholds.ranking_scores(y, proba)
    assert np.isclose(scores["roc_auc"], sk_metrics.roc_auc_score(y, proba))
    assert 0 < scores["positive_rate"] < 1


def test_plots(scored):
    y, proba = scored
    ax = thresholds.roc_plot({"model": proba, "given": ([0, 0.5, 1], [0, 0.8, 1])}, y_true=y)
    assert len(ax.get_lines()) == 3
    ax = thresholds.precision_recall_plot({"model": proba}, y_true=y)
    assert ax.get_xlabel() == "Recall"
    ax = thresholds.sweep_plot(thresholds.threshold_table(y, proba), marker=0.4)
    assert len(ax.get_lines()) == 4
    plt.close("all")


def test_upsample_and_weights():
    df = synthetic.make("insurance_claims", n=200)
    X, y = df.drop(columns="CLAIM"), df["CLAIM"]
    X_up, y_up = thresholds.upsample_minority(X, y)
    counts = y_up.value_counts()
    assert counts.nunique() == 1 and counts.iloc[0] == y.value_counts().max()
    assert len(X_up) == len(y_up) and list(X_up.columns) == list(X.columns)

    from sklearn.utils.class_weight import compute_sample_weight

    weights = thresholds.balanced_weights(y)
    assert np.allclose(weights, compute_sample_weight("balanced", y))


def test_upsample_keeps_balanced_input():
    X = pd.DataFrame({"a": range(10)})
    y = pd.Series([0] * 5 + [1] * 5)
    X_up, y_up = thresholds.upsample_minority(X, y)
    assert y_up.value_counts().to_dict() == {0: 5, 1: 5}
    assert sorted(X_up["a"]) == list(range(10))


def test_upsample_three_classes():
    X = pd.DataFrame({"a": range(9)})
    y = pd.Series(["a"] * 6 + ["b"] * 2 + ["c"])
    _, y_up = thresholds.upsample_minority(X, y)
    assert y_up.value_counts().to_dict() == {"a": 6, "b": 6, "c": 6}


def test_confusion_counts_rejects_labels_that_are_not_0_or_1():
    # coded -1 and 1, three of four right: the old count dropped the -1 rows and gave accuracy 1.0
    with pytest.raises(ValueError, match="to_binary"):
        metrics.confusion_counts([-1, 1, -1, 1], [-1, 1, 1, 1])
    with pytest.raises(ValueError, match="coded 0 and 1"):
        metrics.accuracy(["yes", "no"], ["yes", "no"])
    assert metrics.confusion_counts([True, False], [True, True]) == {
        "tp": 1, "fp": 1, "fn": 0, "tn": 0,
    }  # fmt: skip


def test_to_binary_rejects_missing_labels_and_an_absent_pos_label():
    with pytest.raises(ValueError, match="missing"):
        metrics.to_binary([1.0, float("nan"), 0.0])
    with pytest.raises(ValueError, match="missing"):
        metrics.to_binary(pd.Series(["yes", None, "no"]), "yes")
    with pytest.raises(ValueError, match="not among the labels"):
        metrics.to_binary(["yes", "no", "yes"], pos_label="Yes")
    with pytest.raises(ValueError, match="not among the labels"):
        metrics.to_binary(["yes", "no"])
    # labels already coded 0 and 1 may hold no positive row at all
    assert metrics.to_binary([0, 0, 0]).tolist() == [0, 0, 0]
    # one class against the rest stays allowed
    assert metrics.to_binary(["a", "b", "c"], "a").tolist() == [1, 0, 0]


def test_upsample_keeps_every_original_row():
    X = pd.DataFrame({"a": range(1000)})
    y = pd.Series([1] * 400 + [0] * 600)
    X_up, y_up = thresholds.upsample_minority(X, y)
    assert y_up.value_counts().to_dict() == {0: 600, 1: 600}
    assert set(X["a"]) <= set(X_up["a"])  # no original row is lost
    again, _ = thresholds.upsample_minority(X, y)
    assert X_up.equals(again)  # the default seed makes a rerun identical


def test_roc_plot_draws_the_exact_curve_for_bunched_probabilities():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.05).astype(int)
    proba = np.where(y == 1, rng.random(2000) * 0.03, rng.random(2000) * 0.01)
    ax = thresholds.roc_plot({"model": proba}, y_true=y)
    fpr, tpr = ax.get_lines()[0].get_data()
    plt.close("all")
    # a fixed grid of thresholds has under ten points below 0.03 and misses most of the area
    assert np.isclose(np.trapezoid(tpr, fpr), sk_metrics.roc_auc_score(y, proba))
