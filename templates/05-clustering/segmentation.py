# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Segmentation template
#
# What kinds of rows does your data hold, when nobody has labeled them? Groups of
# similar rows (segments) let you treat each kind differently, such as customers,
# patients, or staff. Finding them is called
# [clustering](../../docs/glossary.md#patterns-time-and-text). This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. The demo groups penguins by their body measurements.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA` and `FEATURES` first, then set
# `K` once you have read the charts.
#
# The steps:
# 1. Put every column on one scale (z-scores: how many
#    [standard deviations](../../docs/glossary.md#statistics) a value sits from its
#    column's average). Otherwise the column with the biggest numbers wins.
# 2. Choose k, the number of groups, with two charts. The
#    [elbow chart](../../docs/glossary.md#patterns-time-and-text) shows where adding
#    groups stops helping much. The
#    [silhouette score](../../docs/glossary.md#patterns-time-and-text) compares each
#    row's distance to its own group with its distance to the next group. It runs from
#    -1 to 1, higher is better.
# 3. Find the groups with k-means, which puts each row with the nearest of k center
#    points. Then describe each group.
# 4. Shuffle each column separately to break the links between columns.
#    Compare the scores. A single shuffle gives only a rough reference.
# 5. Find groups a second way, with Ward hierarchical clustering. It merges the closest
#    rows step by step and draws the merges as a tree (a dendrogram). When the two
#    methods agree, the split does not depend on one method. That alone does not make
#    the groups real.
# 6. Draw the groups on a 2D map. [PCA](../../docs/glossary.md#patterns-time-and-text)
#    (principal component analysis) squeezes the columns into two new ones that keep
#    most of the differences between rows.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/05-clustering/workforce-segments/`.
#
# The saved plots and scores come from the earlier demo run. The input checks
# below also apply when you switch to your own file.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "penguins",
    # The penguins demo leaves out rows with missing inputs and reports how many.
    # For your file, agree on the exclusions before setting this to True.
    "DROP_INCOMPLETE": False,
    # The number columns to group on. Each is put on one scale first (z-scored), so
    # columns with big numbers do not decide the groups alone. Pick a handful of columns
    # that matter for how you would treat each group.
    "FEATURES": ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
    # The number of groups to make. Set it after you read the elbow and silhouette
    # charts.
    "K": 3,
    # The group counts to try in those charts. range(2, 9) tries 2 to 8.
    # Widen it if the best silhouette sits at either end.
    "K_RANGE": range(2, 9),
    # k-means starts from random center points, so one run can land on poor groups.
    # It runs this many times and keeps the best. Raise it if the groups change
    # between runs. Lower it if the run is slow.
    "N_INIT": 50,
    # A column with known groups to compare yours with, such as species. It only checks
    # the groups and never helps make them. Set to None if you have none.
    "COMPARE_WITH": "species",
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import settings
from dskit.cluster import segmentation
from dskit.data import load_table
from dskit.data.validation import exploration_rows

table = load_table(CONFIG["DATA"])
df = exploration_rows(
    table,
    CONFIG["FEATURES"],
    label=CONFIG["COMPARE_WITH"],
    drop_incomplete=CONFIG["DATA"] == "penguins" or CONFIG["DROP_INCOMPLETE"],
)
scaled = segmentation.scale_frame(df, CONFIG["FEATURES"])
n_init = settings.pick(3, CONFIG["N_INIT"])  # FAST mode uses 3
print(f"{len(df):,} rows, {len(CONFIG['FEATURES'])} features")
print(f"rows dropped for gaps in FEATURES: {len(table) - len(df):,} of {len(table):,}")

# %% [markdown]
# ## Choose k

# %%
elbow = segmentation.elbow_data(scaled, [1, *CONFIG["K_RANGE"]], n_init=n_init)
silhouette = segmentation.silhouette_by_k(scaled, CONFIG["K_RANGE"], n_init=n_init)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
segmentation.elbow_plot(elbow, ax=axes[0])
axes[1].plot(silhouette["k"], silhouette["silhouette"], marker="o")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Mean silhouette score")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## k-means segments

# %%
labels = segmentation.kmeans_clusters(scaled, CONFIG["K"], n_init=n_init)
profile = segmentation.cluster_profile(df[CONFIG["FEATURES"]], labels)
profile

# %%
segmentation.profile_vs_overall(profile).round(2)

# %%
# k-means finds groups even in data with none. So compare with shuffled columns: each
# column keeps its values, but the links between columns are gone. If your data scores
# about the same, treat the groups as a convenient split, not a discovery.
# Stability: how alike the groups stay when k-means reruns on random 90% subsets.
# 1 means the same groups, and 0 means no more alike than chance.
rng = np.random.default_rng(settings.SEED)
shuffled = scaled.apply(lambda column: rng.permutation(column.to_numpy()))
real_vs_shuffled = {}
for name, data in {"your data": scaled, "shuffled columns": shuffled}.items():
    groups = segmentation.kmeans_clusters(data, CONFIG["K"], n_init=n_init)
    real_vs_shuffled[name] = {
        "silhouette": segmentation.silhouette_summary(data, groups).loc["overall"].item(),
        "stability": segmentation.stability(
            "k-means", data, k=CONFIG["K"], seed=settings.SEED, n_init=n_init
        ),
    }
pd.DataFrame(real_vs_shuffled).T.round(3)

# %% [markdown]
# ## Hierarchical clustering and agreement

# %%
tree = segmentation.hierarchical_linkage(scaled, method="ward")
segmentation.dendrogram_plot(tree, k=CONFIG["K"])
plt.show()
ward_labels = segmentation.cut_tree(tree, CONFIG["K"], index=scaled.index)
agreement = segmentation.cross_tab(labels, ward_labels)
agreement

# %%
segmentation.best_match_overlap(agreement)

# %%
segmentation.pca_cluster_scatter(scaled, labels)
plt.show()

# %%
# Compare the groups with the known groups, if you named a column.
if CONFIG["COMPARE_WITH"]:
    missing_labels = df[CONFIG["COMPARE_WITH"]].isna().sum()
    if missing_labels:
        print(f"Rows left out of the comparison for missing labels: {missing_labels:,}")
    known = segmentation.cross_tab(
        labels, df[CONFIG["COMPARE_WITH"]], ("k-means", CONFIG["COMPARE_WITH"])
    )
    print(known.to_string())
