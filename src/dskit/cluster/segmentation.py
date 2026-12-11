"""Split rows into segments (clusters) of similar cases, then describe and compare them.

The steps: put columns on one scale, choose the number of clusters k, cluster,
describe each cluster, and compare two clusterings. Functions take and return pandas
tables. Plot functions return their axes, so the same calls work in a notebook and in
a Streamlit page. Clusters are numbered from 1, as in most reporting tools.
"""

from __future__ import annotations

from collections.abc import Iterable

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage
from scipy.spatial.distance import pdist, squareform
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_samples, silhouette_score

from dskit import settings
from dskit.reduce.pca import check_can_scale


def scale_frame(df: pd.DataFrame, columns: list[str] | None = None) -> pd.DataFrame:
    """Return each column on one scale: 0 is average, 1 is one standard deviation above.

    Without this, a column measured in thousands would drown out one measured in ones,
    because clustering compares raw distances. A column with the same value in every
    row cannot be scaled, so it raises a ``ValueError`` that names it.
    """
    data = df[columns] if columns is not None else df.select_dtypes("number")
    data = data.astype(float)
    check_can_scale(data, gaps=False)
    return (data - data.mean()) / data.std(ddof=1)


def elbow_data(
    scaled: pd.DataFrame,
    k_values: Iterable[int] = range(1, 11),
    n_init: int = 10,
    random_state: int = settings.SEED,
) -> pd.DataFrame:
    """Return, for each ``k``, how spread out rows are inside their clusters (lower is tighter).

    The ``wss`` column is the within-cluster sum of squares: the squared distance from
    each row to its cluster center, added up.
    """
    rows = []
    for k in k_values:
        model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(scaled)
        rows.append({"k": k, "wss": model.inertia_})
    return pd.DataFrame(rows)


def elbow_plot(elbow: pd.DataFrame, ax=None, title: str = "Elbow plot for k-means"):
    """Plot spread against ``k`` and return the axes.

    Pick k where the line bends and stops falling fast.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(elbow["k"], elbow["wss"], marker="o")
    ax.set_xticks(list(elbow["k"]))
    ax.set_xlabel("Number of clusters (k)")
    ax.set_ylabel("Total within-cluster sum of squares")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


def kmeans_clusters(
    scaled: pd.DataFrame, k: int, n_init: int = 10, random_state: int = settings.SEED
) -> pd.Series:
    """Run k-means and return each row's cluster, numbered 1 to k.

    The spread inside clusters is kept in ``labels.attrs["wss"]``.
    """
    model = KMeans(n_clusters=k, n_init=n_init, random_state=random_state).fit(scaled)
    labels = pd.Series(model.labels_ + 1, index=scaled.index, name="clusterID")
    labels.attrs["wss"] = float(model.inertia_)
    return labels


def cluster_sizes(labels: pd.Series) -> pd.Series:
    """Return the number of rows in each cluster, ordered by cluster id."""
    return labels.value_counts().sort_index().rename("size")


def cluster_profile(df: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Return the average of each column per cluster, with sizes and an ``overall`` row."""
    numeric = df.select_dtypes("number")
    profile = numeric.groupby(labels.to_numpy()).mean()
    profile.index = profile.index.astype(str)
    profile.insert(0, "size", cluster_sizes(labels).to_numpy())
    overall = numeric.mean().to_frame("overall").T
    overall.insert(0, "size", len(df))
    profile = pd.concat([profile, overall])
    profile.index.name = "cluster"
    return profile


def profile_vs_overall(profile: pd.DataFrame) -> pd.DataFrame:
    """Return each cluster average over the overall average: 1.0 is typical, 2.0 double.

    A ratio only reads this way when the overall average is above 0. Any other column,
    such as a temperature or a profit that averages 0 or less, gets a missing ratio, and
    a printed note names it. If no column has an average above 0, it raises a
    ``ValueError``.
    """
    values = profile.drop(columns="size")
    overall = values.loc["overall"]
    # Scaled columns average 0 up to rounding, so count a hair above 0 as 0 too.
    positive = overall > 1e-9 * values.abs().max()
    not_positive = [str(column) for column in values.columns if not positive[column]]
    if len(not_positive) == values.shape[1]:
        raise ValueError(
            "No column has an overall average above 0, so no ratio can be worked out. "
            "Pass the raw columns, not scaled ones."
        )
    if not_positive:
        print(
            f"No ratio for these columns, because their overall average is 0 or below: "
            f"{not_positive}. Read their averages in the profile table."
        )
    return values.drop(index="overall") / overall.where(positive)


def hierarchical_linkage(scaled: pd.DataFrame, method: str = "ward") -> np.ndarray:
    """Return a merge tree: start with every row alone, join the closest groups step by step.

    ``ward`` joins the two groups whose merge adds the least spread inside groups.
    """
    return linkage(np.asarray(scaled, dtype=float), method=method, metric="euclidean")


def cut_tree(linkage_matrix: np.ndarray, k: int, index=None) -> pd.Series:
    """Return the clusters from cutting a merge tree into ``k``, numbered 1 to k."""
    labels = fcluster(linkage_matrix, t=k, criterion="maxclust")
    return pd.Series(labels, index=index, name="clusterID")


def dendrogram_plot(
    linkage_matrix: np.ndarray,
    k: int | None = None,
    ax=None,
    truncate_leaves: int | None = 40,
    title: str = "Hierarchical clustering dendrogram",
):
    """Draw the merge tree, one color for each of the top ``k`` branches; return the axes.

    Big trees show only the last ``truncate_leaves`` merges so the plot stays readable.
    Pass ``None`` to draw every row.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    threshold = None
    if k is not None and k > 1:
        heights = np.sort(linkage_matrix[:, 2])
        threshold = (heights[-k] + heights[-k + 1]) / 2
        ax.axhline(threshold, color="gray", linestyle="--", linewidth=1)
    truncate = {}
    if truncate_leaves is not None and len(linkage_matrix) + 1 > truncate_leaves:
        truncate = {"truncate_mode": "lastp", "p": truncate_leaves, "show_contracted": True}
    dendrogram(
        linkage_matrix,
        ax=ax,
        color_threshold=threshold if threshold is not None else 0,
        above_threshold_color="gray",
        no_labels=not truncate,
        **truncate,
    )
    ax.set_ylabel("Merge height")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


def cross_tab(labels_a: pd.Series, labels_b: pd.Series, names=("k-means", "hierarchical")):
    """Return a cross-count of two clusterings of the same rows (first in rows, second in columns)."""
    table = pd.crosstab(np.asarray(labels_a), np.asarray(labels_b))
    table.index.name, table.columns.name = names
    return table


def best_match_overlap(table: pd.DataFrame) -> pd.DataFrame:
    """Return, for each row of a :func:`cross_tab`, the closest-matching cluster and overlap."""
    return pd.DataFrame(
        {
            "size": table.sum(axis=1),
            "best_match": table.idxmax(axis=1),
            "overlap_pct": (table.max(axis=1) / table.sum(axis=1) * 100).round(1),
        }
    )


def distance_summary(scaled: pd.DataFrame, labels: pd.Series) -> tuple[pd.Series, pd.DataFrame]:
    """Return the average straight-line distances inside and between clusters.

    Returns ``(within, between)``. ``within[c]`` is the average distance between two
    members of cluster ``c``. ``between.loc[a, b]`` is the average distance from a
    member of ``a`` to a member of ``b``. The diagonal repeats ``within``.
    """
    distances = squareform(pdist(np.asarray(scaled, dtype=float), metric="euclidean"))
    cluster_of = np.asarray(labels)
    clusters = np.sort(np.unique(cluster_of))
    between = pd.DataFrame(index=clusters, columns=clusters, dtype=float)
    within = pd.Series(index=clusters, dtype=float, name="within")
    for a in clusters:
        in_a = cluster_of == a
        for b in clusters:
            block = distances[np.ix_(in_a, cluster_of == b)]
            if a == b:
                # Leave out each row's zero distance to itself.
                n = in_a.sum()
                between.loc[a, b] = block.sum() / (n * (n - 1)) if n > 1 else 0.0
            else:
                between.loc[a, b] = block.mean()
        within[a] = between.loc[a, a]
    between.index.name = between.columns.name = "cluster"
    within.index.name = "cluster"
    return within, between


def separation_ratios(within: pd.Series, between: pd.DataFrame) -> pd.DataFrame:
    """Return distance to other clusters over distance inside. Above 1 means well apart."""
    ratio = between.div(within, axis=0)
    for cluster in ratio.index:
        ratio.loc[cluster, cluster] = np.nan
    return ratio


def silhouette_by_k(
    scaled: pd.DataFrame,
    k_values: Iterable[int] = range(2, 11),
    n_init: int = 10,
    random_state: int = settings.SEED,
) -> pd.DataFrame:
    """Return the average silhouette score of k-means for each ``k`` of 2 or more.

    Silhouette runs from -1 to 1. Higher means rows sit closer to their own cluster.
    """
    rows = []
    for k in k_values:
        labels = kmeans_clusters(scaled, k, n_init=n_init, random_state=random_state)
        rows.append({"k": k, "silhouette": silhouette_score(scaled, labels)})
    return pd.DataFrame(rows)


def silhouette_summary(scaled: pd.DataFrame, labels: pd.Series) -> pd.DataFrame:
    """Return the average silhouette score per cluster, plus an ``overall`` row."""
    values = pd.Series(silhouette_samples(scaled, labels), index=scaled.index)
    per_cluster = values.groupby(np.asarray(labels)).mean()
    per_cluster.index = per_cluster.index.astype(str)
    per_cluster["overall"] = values.mean()
    summary = per_cluster.to_frame("silhouette")
    summary.index.name = "cluster"
    return summary


def pca_cluster_scatter(
    scaled: pd.DataFrame, labels: pd.Series, ax=None, title: str = "Clusters on the first two PCs"
):
    """Plot rows on the two main directions of spread (PCA), colored by cluster; return axes."""
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5.5))
    pca = PCA(n_components=2, random_state=settings.SEED)
    coords = pca.fit_transform(scaled)
    frame = pd.DataFrame(
        {"PC1": coords[:, 0], "PC2": coords[:, 1], "cluster": np.asarray(labels).astype(str)}
    )
    # Sort "10" after "9", not after "1".
    order = sorted(frame["cluster"].unique(), key=lambda name: (len(name), name))
    sns.scatterplot(
        data=frame, x="PC1", y="PC2", hue="cluster", hue_order=order, palette="colorblind",
        alpha=0.6, s=18, ax=ax,
    )  # fmt: skip
    ratio = pca.explained_variance_ratio_
    ax.set_xlabel(f"PC1 ({ratio[0]:.0%} of variance)")
    ax.set_ylabel(f"PC2 ({ratio[1]:.0%} of variance)")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


# Comparing clustering methods

METHODS = ("k-means", "hierarchical", "gaussian mixture", "density")


def cluster_with(
    method: str,
    data,
    k: int = 3,
    seed: int = settings.SEED,
    min_cluster_size: int | None = None,
    n_init: int = 10,
) -> pd.Series:
    """Return each row's group from one of ``METHODS``. Groups are numbered from 1.

    * k-means: round groups of similar size around k centers.
    * hierarchical: Ward merging, joining the closest groups until k are left.
    * gaussian mixture: oval groups that may overlap and differ in size.
    * density: HDBSCAN finds dense areas of any shape and ignores ``k``. Rows that
      fit no dense area get group 0, which means "no group". If no area is dense
      enough, every row gets 0: a sign the data may have no clear groups. A dense
      area needs ``min_cluster_size`` rows. Left as None, that is 2% of the rows given
      (at least 10), so it shrinks when you pass fewer rows.

    ``n_init`` is how many times k-means starts over from new centers, keeping the best.
    """
    from sklearn.cluster import HDBSCAN, AgglomerativeClustering
    from sklearn.mixture import GaussianMixture

    values = np.asarray(data, dtype=float)
    if method == "k-means":
        labels = KMeans(n_clusters=k, n_init=n_init, random_state=seed).fit_predict(values)
    elif method == "hierarchical":
        labels = AgglomerativeClustering(n_clusters=k, linkage="ward").fit_predict(values)
    elif method == "gaussian mixture":
        model = GaussianMixture(n_components=k, n_init=3, random_state=seed)
        labels = model.fit(values).predict(values)
    elif method == "density":
        # A dense area needs at least 2% of the rows (and at least 10)
        # to count as a group.
        size = min_cluster_size or max(10, round(0.02 * len(values)))
        labels = HDBSCAN(min_cluster_size=size, copy=True).fit_predict(values)
    else:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}.")
    index = data.index if isinstance(data, pd.DataFrame) else None
    return pd.Series(labels + 1, index=index, name="cluster")


def stability(
    method: str,
    data,
    k: int = 3,
    runs: int = 5,
    share: float = 0.9,
    seed: int = settings.SEED,
    **kwargs,
) -> float:
    """Return how much the groups agree when the method runs again on slightly different data.

    Each run draws a different random 90% of the rows, with a different seed, and
    clusters them again. The groups are compared with the full-data groups using the
    adjusted Rand index: 1 means the same groups, 0 means no more alike than chance.
    Returns the average over ``runs``, or NaN when the method finds fewer than 2 groups.
    Extra keyword arguments, such as ``n_init``, go to :func:`cluster_with`.
    """
    from sklearn.metrics import adjusted_rand_score

    frame = pd.DataFrame(np.asarray(data, dtype=float))
    full = cluster_with(method, frame, k, seed=seed, **kwargs)
    if full[full > 0].nunique() < 2:
        return float("nan")  # nothing to compare when no groups were found
    scores = []
    for run in range(1, runs + 1):
        rng = np.random.default_rng(seed + run)
        rows = np.sort(rng.choice(len(frame), int(share * len(frame)), replace=False))
        again = cluster_with(method, frame.iloc[rows], k, seed=seed + run, **kwargs)
        scores.append(adjusted_rand_score(full.iloc[rows], again))
    return float(np.mean(scores))


def compare_methods(
    data,
    k: int = 3,
    methods: Iterable[str] = METHODS,
    seed: int = settings.SEED,
    runs: int = 5,
    **kwargs,
) -> tuple[dict[str, pd.Series], pd.DataFrame]:
    """Run each method on the same rows, score it, and return the groups and the scores.

    Returns the groups from each method and a table with: groups found, the share of
    rows left without a group, the silhouette score (higher means tighter, better
    separated groups; rows without a group are left out) and stability (see
    :func:`stability`).
    """
    values = np.asarray(data, dtype=float)
    all_labels, rows = {}, []
    for method in methods:
        labels = cluster_with(method, data, k, seed=seed, **kwargs)
        all_labels[method] = labels
        grouped = labels.to_numpy() > 0
        found = labels[grouped].nunique()
        silhouette = (
            silhouette_score(values[grouped], labels[grouped]) if found > 1 else float("nan")
        )
        rows.append(
            {
                "method": method,
                "groups found": found,
                "no group %": round(100 * (1 - grouped.mean()), 1),
                "silhouette": round(float(silhouette), 3),
                "stability": round(stability(method, data, k, runs, seed=seed, **kwargs), 3),
            }
        )
    return all_labels, pd.DataFrame(rows).set_index("method")


def plot_groups(data, labels: pd.Series, ax=None, title: str = ""):
    """Scatter the rows colored by group and return the axes. Ungrouped rows (0) are gray x's.

    Two columns are plotted as they are. More columns are first squeezed to two with PCA.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(5, 4))
    values = np.asarray(data, dtype=float)
    if values.shape[1] > 2:
        values = PCA(n_components=2, random_state=settings.SEED).fit_transform(values)
    labels = np.asarray(labels)
    noise = labels == 0
    ax.scatter(values[noise, 0], values[noise, 1], c="lightgray", marker="x", s=12)
    palette = sns.color_palette("colorblind")
    color_of = {
        group: palette[i % len(palette)] for i, group in enumerate(np.unique(labels[~noise]))
    }
    colors = [color_of[group] for group in labels[~noise]]
    ax.scatter(values[~noise, 0], values[~noise, 1], c=colors, s=12)
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.set_xticks([])
    ax.set_yticks([])
    return ax
