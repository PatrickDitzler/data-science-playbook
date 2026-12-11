from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dskit import anomaly


@pytest.fixture
def rows():
    """200 rows on a line, plus 4 rows far off it."""
    rng = np.random.default_rng(0)
    along = rng.normal(size=200)  # position along the line
    normal = np.column_stack(
        [along, 2 * along + rng.normal(0, 0.05, 200), rng.normal(0, 0.05, 200)]
    )
    odd = np.array([[0, 3, 0], [1, -2, 0], [-1, 2, 0], [0, 0, 3]])
    X = np.vstack([normal, odd])
    labels = np.r_[np.zeros(200, int), np.ones(4, int)]
    return X, labels


def test_pca_finds_rows_off_the_pattern(rows):
    X, labels = rows
    pca = anomaly.fit_pca(X[:200], variance=0.9)
    scores = {"pca": anomaly.rebuild_error(X, pca.inverse_transform(pca.transform(X)))}
    table = anomaly.check_methods(labels, scores)
    assert table.loc["pca", "found in top 4"] == 4
    assert table.loc["pca", "average precision"] == pytest.approx(1.0)
    assert table.loc["random order", "average precision"] == pytest.approx(4 / 204)


def test_forest_finds_extreme_rows_that_fit_the_pattern(rows):
    X, _ = rows
    extreme = np.array([[9.0, 18.0, 0.0]])  # on the line, but far out along it
    pca = anomaly.fit_pca(X[:200], variance=0.9)
    forest = anomaly.forest_scores(X[:200], np.vstack([X[:200], extreme]))
    pca_error = anomaly.rebuild_error(extreme, pca.inverse_transform(pca.transform(extreme)))
    assert forest[-1] > np.quantile(forest[:200], 0.95)
    assert pca_error[0] < 0.01


def test_forest_scores_train_when_no_x(rows):
    X, _ = rows
    assert anomaly.forest_scores(X, n_trees=20).shape == (len(X),)


def test_rebuild_error_checks_shapes():
    assert anomaly.rebuild_error([[1, 2]], [[1, 4]]).tolist() == [2.0]
    with pytest.raises(ValueError, match="must match"):
        anomaly.rebuild_error([[1, 2]], [[1, 2, 3]])


def test_flag_top_and_table():
    scores = np.arange(100, dtype=float)
    flags, cutoff = anomaly.flag_top(scores, 0.05)
    assert flags.sum() == 5 and cutoff == pytest.approx(94.05)
    labels = (scores >= 97).astype(int)
    table = anomaly.flag_table(scores, [0.01, 0.05], labels)
    assert table["rows flagged"].tolist() == [1, 5]
    assert table["known anomalies flagged"].tolist() == [1, 3]
    assert table["recall"].tolist() == [pytest.approx(1 / 3), 1.0]
    assert "precision" not in anomaly.flag_table(scores, [0.05]).columns
    with pytest.raises(ValueError, match="between 0 and 1"):
        anomaly.flag_top(scores, 5)


def test_unusual_columns_names_the_odd_column():
    reference = pd.DataFrame({"a": np.arange(10.0), "b": np.ones(10), "name": list("abcdefghij")})
    frame = pd.DataFrame({"a": [4.0, 100.0], "b": [1.0, 1.0]}, index=["x", "y"])
    unusual = anomaly.unusual_columns(frame, ["y"], reference, top=1)
    assert unusual.loc["y", "unusual 1"] == "a = 100 (typical 4.5)"


def test_unusual_columns_handles_no_rows_and_repeated_labels():
    reference = pd.DataFrame({"a": np.arange(10.0), "b": np.ones(10)})
    frame = pd.DataFrame({"a": [4.0, 100.0, 5.0], "b": [1.0, 1.0, 1.0]}, index=["x", "y", "y"])
    assert anomaly.unusual_columns(frame, [], reference).empty
    with pytest.raises(ValueError, match="more than once"):
        anomaly.unusual_columns(frame, ["y"], reference)
    # A label that points at one row still works beside repeated ones.
    assert list(anomaly.unusual_columns(frame, ["x"], reference).index) == ["x"]


def test_unusual_columns_ranks_every_column_in_one_unit():
    # "wide" has an interquartile range of 1.349, so its spread is 1 on both scales.
    # "narrow" is almost always 0, so its range is 0 and its standard deviation is used.
    wide = np.linspace(-1.349, 1.349, 101)
    narrow = np.r_[np.zeros(99), 1.4, -1.4]
    reference = pd.DataFrame({"wide": wide, "narrow": narrow})
    spread = reference["narrow"].std()
    frame = pd.DataFrame({"wide": [3.0], "narrow": [2.5 * spread]})
    unusual = anomaly.unusual_columns(frame, [0], reference, top=1)
    # 3 spreads from typical beats 2.5 spreads. Undivided, the range would rank it second.
    assert unusual.loc[0, "unusual 1"].startswith("wide")


def test_autoencoder_shape_and_bottleneck_check():
    pytest.importorskip("keras")
    from dskit.deep.autoencoder import build_autoencoder

    model = build_autoencoder(6, hidden=(4,), bottleneck=2)
    assert model.output_shape == (None, 6)
    assert model.get_layer("bottleneck").units == 2
    with pytest.raises(ValueError, match="smaller than the number of columns"):
        build_autoencoder(3, bottleneck=3)
