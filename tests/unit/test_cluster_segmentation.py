from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import cdist
from sklearn.metrics import silhouette_score

from dskit.cluster import segmentation as seg
from dskit.data import synthetic

VARS = ["Age", "MonthlyIncome", "PercentSalaryHike", "YearsAtCompany"]


@pytest.fixture
def employees():
    return synthetic.make("employee_attrition", n=200)


@pytest.fixture
def scaled(employees):
    return seg.scale_frame(employees, VARS)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_scale_frame_matches_sample_zscore(employees, scaled):
    x = employees["Age"].to_numpy(dtype=float)
    assert np.allclose(scaled["Age"], (x - x.mean()) / x.std(ddof=1))
    assert list(scaled.columns) == VARS
    # without columns, every numeric column is scaled
    assert seg.scale_frame(employees).shape[1] == employees.select_dtypes("number").shape[1]


def test_elbow_data_decreases_and_plot(scaled):
    elbow = seg.elbow_data(scaled, range(1, 5), n_init=3)
    assert list(elbow["k"]) == [1, 2, 3, 4]
    assert elbow["wss"].is_monotonic_decreasing
    # k=1 inertia is the total sum of squares about the mean
    assert np.isclose(elbow["wss"].iloc[0], ((scaled - scaled.mean()) ** 2).to_numpy().sum())
    ax = seg.elbow_plot(elbow)
    assert ax.get_xlabel().startswith("Number of clusters")


def test_kmeans_clusters_sizes_and_profile(employees, scaled):
    labels = seg.kmeans_clusters(scaled, 4, n_init=3)
    assert set(labels) == {1, 2, 3, 4}
    assert labels.index.equals(scaled.index)
    assert labels.attrs["wss"] > 0
    sizes = seg.cluster_sizes(labels)
    assert sizes.sum() == len(employees)
    profile = seg.cluster_profile(employees[VARS], labels)
    assert list(profile.index) == ["1", "2", "3", "4", "overall"]
    assert profile.loc["overall", "size"] == len(employees)
    assert np.isclose(profile.loc["overall", "Age"], employees["Age"].mean())
    # size-weighted cluster means recover the overall mean
    parts = profile.drop(index="overall")
    assert np.isclose((parts["Age"] * parts["size"]).sum() / len(employees),
                      employees["Age"].mean())  # fmt: skip
    rel = seg.profile_vs_overall(profile)
    assert rel.shape == (4, len(VARS))


def test_hierarchical_matches_scipy_ward(scaled):
    Z = seg.hierarchical_linkage(scaled)
    assert np.allclose(Z, linkage(scaled.to_numpy(), method="ward"))
    labels = seg.cut_tree(Z, 4, index=scaled.index)
    assert labels.nunique() == 4
    ax = seg.dendrogram_plot(Z, k=4)
    assert ax.get_ylabel() == "Merge height"
    seg.dendrogram_plot(Z, truncate_leaves=None)


def test_cross_tab_and_overlap(scaled):
    a = seg.kmeans_clusters(scaled, 3, n_init=3)
    table = seg.cross_tab(a, a)
    assert np.array_equal(np.diag(table), seg.cluster_sizes(a).to_numpy())
    overlap = seg.best_match_overlap(table)
    assert (overlap["overlap_pct"] == 100).all()
    assert list(overlap["best_match"]) == list(table.index)


def test_distance_summary_matches_brute_force(scaled):
    labels = seg.kmeans_clusters(scaled, 3, n_init=3)
    within, between = seg.distance_summary(scaled, labels)
    X = scaled.to_numpy()
    for c in (1, 2, 3):
        pts = X[labels.to_numpy() == c]
        d = cdist(pts, pts)
        n = len(pts)
        assert np.isclose(within[c], d.sum() / (n * (n - 1)))
    other = X[labels.to_numpy() == 2]
    assert np.isclose(between.loc[1, 2], cdist(X[labels.to_numpy() == 1], other).mean())
    assert np.allclose(between.to_numpy(), between.to_numpy().T)
    ratios = seg.separation_ratios(within, between)
    assert np.isnan(ratios.loc[1, 1])
    assert np.isclose(ratios.loc[1, 2], between.loc[1, 2] / within[1])


def test_silhouette_helpers(scaled):
    by_k = seg.silhouette_by_k(scaled, range(2, 4), n_init=3)
    assert list(by_k["k"]) == [2, 3]
    assert by_k["silhouette"].between(-1, 1).all()
    labels = seg.kmeans_clusters(scaled, 3, n_init=3)
    summary = seg.silhouette_summary(scaled, labels)
    assert np.isclose(summary.loc["overall", "silhouette"], silhouette_score(scaled, labels))
    assert len(summary) == 4


def test_pca_cluster_scatter(scaled):
    labels = seg.kmeans_clusters(scaled, 3, n_init=3)
    ax = seg.pca_cluster_scatter(scaled, labels)
    assert ax.get_xlabel().startswith("PC1")
    assert len(ax.get_legend().get_texts()) == 3


def test_frames_only_inputs_are_not_modified(employees):
    before = employees.copy()
    seg.scale_frame(employees, VARS)
    pd.testing.assert_frame_equal(employees, before)


@pytest.mark.parametrize("method", seg.METHODS)
def test_each_method_finds_clear_blobs(method):
    from sklearn.datasets import make_blobs
    from sklearn.metrics import adjusted_rand_score

    points, truth = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=0)
    labels = seg.cluster_with(method, points, k=3)
    grouped = labels.to_numpy() > 0
    assert grouped.mean() > 0.8
    assert adjusted_rand_score(truth[grouped], labels[grouped]) > 0.9


def test_compare_methods_table_and_stability():
    from sklearn.datasets import make_blobs

    points, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.5, random_state=0)
    labels, table = seg.compare_methods(points, k=3, runs=3)
    assert set(labels) == set(seg.METHODS)
    assert list(table.columns) == ["groups found", "no group %", "silhouette", "stability"]
    assert (table["stability"] > 0.9).all()
    noise = np.random.default_rng(0).normal(size=(200, 2))
    assert seg.stability("k-means", noise, k=4, runs=3) < table.loc["k-means", "stability"]


def test_unknown_cluster_method():
    with pytest.raises(ValueError, match="method must be"):
        seg.cluster_with("magic", np.zeros((5, 2)))
