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

from dskit.cluster import segmentation
from dskit.data import synthetic

VARS = ["Age", "MonthlyIncome", "PercentSalaryHike", "YearsAtCompany"]


@pytest.fixture
def employees():
    return synthetic.make("employee_attrition", n=200)


@pytest.fixture
def scaled(employees):
    return segmentation.scale_frame(employees, VARS)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_scale_frame_matches_sample_zscore(employees, scaled):
    ages = employees["Age"].to_numpy(dtype=float)
    assert np.allclose(scaled["Age"], (ages - ages.mean()) / ages.std(ddof=1))
    assert list(scaled.columns) == VARS
    # without columns, every numeric column is scaled
    assert (
        segmentation.scale_frame(employees).shape[1] == employees.select_dtypes("number").shape[1]
    )


def test_elbow_data_decreases_and_plot(scaled):
    elbow = segmentation.elbow_data(scaled, range(1, 5), n_init=3)
    assert list(elbow["k"]) == [1, 2, 3, 4]
    assert elbow["wss"].is_monotonic_decreasing
    # k=1 inertia is the total sum of squares about the mean
    assert np.isclose(elbow["wss"].iloc[0], ((scaled - scaled.mean()) ** 2).to_numpy().sum())
    ax = segmentation.elbow_plot(elbow)
    assert ax.get_xlabel().startswith("Number of clusters")


def test_kmeans_clusters_sizes_and_profile(employees, scaled):
    labels = segmentation.kmeans_clusters(scaled, 4, n_init=3)
    assert set(labels) == {1, 2, 3, 4}
    assert labels.index.equals(scaled.index)
    assert labels.attrs["wss"] > 0
    sizes = segmentation.cluster_sizes(labels)
    assert sizes.sum() == len(employees)
    profile = segmentation.cluster_profile(employees[VARS], labels)
    assert list(profile.index) == ["1", "2", "3", "4", "overall"]
    assert profile.loc["overall", "size"] == len(employees)
    assert np.isclose(profile.loc["overall", "Age"], employees["Age"].mean())
    # size-weighted cluster means recover the overall mean
    parts = profile.drop(index="overall")
    weighted_mean = (parts["Age"] * parts["size"]).sum() / len(employees)
    assert np.isclose(weighted_mean, employees["Age"].mean())
    relative = segmentation.profile_vs_overall(profile)
    assert relative.shape == (4, len(VARS))


def test_hierarchical_matches_scipy_ward(scaled):
    Z = segmentation.hierarchical_linkage(scaled)
    assert np.allclose(Z, linkage(scaled.to_numpy(), method="ward"))
    labels = segmentation.cut_tree(Z, 4, index=scaled.index)
    assert labels.nunique() == 4
    ax = segmentation.dendrogram_plot(Z, k=4)
    assert ax.get_ylabel() == "Merge height"
    segmentation.dendrogram_plot(Z, truncate_leaves=None)


def test_cross_tab_and_overlap(scaled):
    labels = segmentation.kmeans_clusters(scaled, 3, n_init=3)
    table = segmentation.cross_tab(labels, labels)
    assert np.array_equal(np.diag(table), segmentation.cluster_sizes(labels).to_numpy())
    overlap = segmentation.best_match_overlap(table)
    assert (overlap["overlap_pct"] == 100).all()
    assert list(overlap["best_match"]) == list(table.index)


def test_distance_summary_matches_brute_force(scaled):
    labels = segmentation.kmeans_clusters(scaled, 3, n_init=3)
    within, between = segmentation.distance_summary(scaled, labels)
    X = scaled.to_numpy()
    label_array = labels.to_numpy()
    for cluster in (1, 2, 3):
        points = X[label_array == cluster]
        n = len(points)
        # mean distance over every ordered pair of different points
        assert np.isclose(within[cluster], cdist(points, points).sum() / (n * (n - 1)))
    first, second = X[label_array == 1], X[label_array == 2]
    assert np.isclose(between.loc[1, 2], cdist(first, second).mean())
    assert np.allclose(between.to_numpy(), between.to_numpy().T)
    ratios = segmentation.separation_ratios(within, between)
    assert np.isnan(ratios.loc[1, 1])
    assert np.isclose(ratios.loc[1, 2], between.loc[1, 2] / within[1])


def test_silhouette_helpers(scaled):
    by_k = segmentation.silhouette_by_k(scaled, range(2, 4), n_init=3)
    assert list(by_k["k"]) == [2, 3]
    assert by_k["silhouette"].between(-1, 1).all()
    labels = segmentation.kmeans_clusters(scaled, 3, n_init=3)
    summary = segmentation.silhouette_summary(scaled, labels)
    assert np.isclose(summary.loc["overall", "silhouette"], silhouette_score(scaled, labels))
    assert len(summary) == 4


def test_pca_cluster_scatter(scaled):
    labels = segmentation.kmeans_clusters(scaled, 3, n_init=3)
    ax = segmentation.pca_cluster_scatter(scaled, labels)
    assert ax.get_xlabel().startswith("PC1")
    assert len(ax.get_legend().get_texts()) == 3


def test_frames_only_inputs_are_not_modified(employees):
    before = employees.copy()
    segmentation.scale_frame(employees, VARS)
    pd.testing.assert_frame_equal(employees, before)


@pytest.mark.parametrize("method", segmentation.METHODS)
def test_each_method_finds_clear_blobs(method):
    from sklearn.datasets import make_blobs
    from sklearn.metrics import adjusted_rand_score

    points, truth = make_blobs(n_samples=300, centers=3, cluster_std=0.5, random_state=0)
    labels = segmentation.cluster_with(method, points, k=3)
    grouped = labels.to_numpy() > 0
    assert grouped.mean() > 0.8
    assert adjusted_rand_score(truth[grouped], labels[grouped]) > 0.9


def test_compare_methods_table_and_stability():
    from sklearn.datasets import make_blobs

    points, _ = make_blobs(n_samples=200, centers=3, cluster_std=0.5, random_state=0)
    labels, table = segmentation.compare_methods(points, k=3, runs=3)
    assert set(labels) == set(segmentation.METHODS)
    assert list(table.columns) == ["groups found", "no group %", "silhouette", "stability"]
    assert (table["stability"] > 0.9).all()
    noise = np.random.default_rng(0).normal(size=(200, 2))
    assert segmentation.stability("k-means", noise, k=4, runs=3) < table.loc["k-means", "stability"]


def test_unknown_cluster_method():
    with pytest.raises(ValueError, match="method must be"):
        segmentation.cluster_with("magic", np.zeros((5, 2)))


def test_scale_frame_names_a_column_that_never_changes(employees):
    flat = employees.assign(Flat=7)
    with pytest.raises(ValueError, match=r"same value in every row: \['Flat'\]"):
        segmentation.scale_frame(flat, [*VARS, "Flat"])


def test_profile_vs_overall_leaves_out_averages_that_are_not_positive(employees, scaled, capsys):
    labels = segmentation.kmeans_clusters(scaled, 3, n_init=3)
    # A profit can average below 0. Its ratio would flip, so it is left missing.
    mixed = employees[VARS].assign(Profit=-employees["MonthlyIncome"])
    relative = segmentation.profile_vs_overall(segmentation.cluster_profile(mixed, labels))
    assert relative["Profit"].isna().all()
    assert relative[VARS].notna().all().all()
    assert "['Profit']" in capsys.readouterr().out
    # Scaled columns all average 0, so nothing at all can be worked out.
    with pytest.raises(ValueError, match="No column has an overall average above 0"):
        segmentation.profile_vs_overall(segmentation.cluster_profile(scaled, labels))


def test_n_init_reaches_kmeans_through_stability(monkeypatch):
    seen = []
    real = segmentation.KMeans

    def recording(*args, **kwargs):
        seen.append(kwargs["n_init"])
        return real(*args, **kwargs)

    monkeypatch.setattr(segmentation, "KMeans", recording)
    points = np.random.default_rng(0).normal(size=(60, 2))
    segmentation.cluster_with("k-means", points, k=2)
    segmentation.stability("k-means", points, k=2, runs=2, n_init=4)
    assert seen == [10, 4, 4, 4]


def test_plot_groups_uses_the_colorblind_palette():
    import seaborn as sns
    from matplotlib.colors import to_rgba

    points = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    ax = segmentation.plot_groups(points, pd.Series([0, 1, 2, 2]))
    palette = sns.color_palette("colorblind")
    drawn = ax.collections[-1].get_facecolors()
    expected = [to_rgba(palette[0]), to_rgba(palette[1]), to_rgba(palette[1])]
    assert np.allclose(drawn, expected)
