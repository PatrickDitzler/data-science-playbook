import numpy as np
import pytest
from sklearn.metrics import f1_score, precision_score, recall_score

from dskit.tabular.multiclass import confused_pairs, per_class_table

Y_TRUE = ["a"] * 6 + ["b"] * 3 + ["c"] * 1
Y_PRED = ["a"] * 5 + ["b"] + ["b", "b", "a"] + ["a"]


def test_per_class_table_matches_scikit_learn():
    table = per_class_table(Y_TRUE, Y_PRED)
    assert list(table.index) == ["a", "b", "c", "macro average", "weighted average"]
    assert table.loc["a", "rows"] == 6
    assert table.loc["c", "recall"] == 0
    for average in ["macro", "weighted"]:
        row = table.loc[f"{average} average"]
        assert row["precision"] == pytest.approx(
            precision_score(Y_TRUE, Y_PRED, average=average, zero_division=0)
        )
        assert row["recall"] == pytest.approx(recall_score(Y_TRUE, Y_PRED, average=average))
        assert row["F1"] == pytest.approx(f1_score(Y_TRUE, Y_PRED, average=average))


def test_macro_average_counts_a_missed_rare_class_more():
    table = per_class_table(Y_TRUE, Y_PRED)
    assert table.loc["macro average", "recall"] < table.loc["weighted average", "recall"]


def test_confused_pairs_lists_mix_ups_by_count():
    pairs = confused_pairs(Y_TRUE, Y_PRED)
    assert len(pairs) == 3
    assert set(pairs.columns) == {"actual", "predicted", "count", "share of class"}
    assert pairs["count"].sum() == int(np.sum(np.array(Y_TRUE) != np.array(Y_PRED)))
    rare_row = pairs[pairs["actual"] == "c"].iloc[0]
    assert rare_row["predicted"] == "a" and rare_row["share of class"] == 1.0


def test_a_class_that_is_only_predicted_still_counts():
    y_true = ["cat"] * 3 + ["dog"] * 3
    y_pred = ["cat", "bird", "bird", "dog", "dog", "bird"]
    table = per_class_table(y_true, y_pred)
    assert list(table.index)[:3] == ["bird", "cat", "dog"]
    assert table.loc["bird", "rows"] == 0 and table.loc["bird", "recall"] == 0
    assert table.loc["macro average", "precision"] == pytest.approx(2 / 3)
    pairs = confused_pairs(y_true, y_pred)
    assert pairs["count"].sum() == 3 and set(pairs["predicted"]) == {"bird"}
