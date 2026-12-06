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
# What kinds of rows does your data hold, when nobody has labelled them? Groups of
# similar rows (segments) let you treat each kind differently, such as customers,
# patients or staff. The demo groups penguins by their body measurements.
#
# Edit only the `CONFIG` cell, then run every cell from the top. Set `DATA` and
# `FEATURES` first, then set `K` once you have read the charts.
#
# The steps:
# 1. Put every column on one scale (z-scores: how many standard deviations a value sits
#    from its column's average). Otherwise the column with the biggest numbers wins.
# 2. Choose k, the number of groups, with two charts. The elbow chart shows where adding
#    groups stops helping much. The silhouette score compares each row's distance to its
#    own group with its distance to the next group. It runs from -1 to 1, higher is better.
# 3. Find the groups with k-means, which puts each row with the nearest of k centre
#    points. Then describe each group.
# 4. Check the split against shuffled columns. Each column is mixed up on its own, so
#    no groups remain. Real groups beat it by about 0.1 in silhouette or more.
# 5. Find groups a second way, with Ward hierarchical clustering. It merges the closest
#    rows step by step and draws the merges as a tree (a dendrogram). When the two
#    methods agree, the split does not depend on one method. That alone does not make
#    the groups real.
# 6. Draw the groups on a 2D map. PCA (principal component analysis) squeezes the
#    columns into two new ones that keep most of the differences between rows.
#
# Worked example: `examples/05-clustering/workforce-segments/`.
#
# This notebook runs on the CPU; its libraries do not use a GPU.

# %%
CONFIG = {
    # Your data. Use a built-in dataset name (list them with `uv run python -m dskit.doctor --datasets`)
    # or a path to your own CSV, Parquet or Excel file.
    "DATA": "penguins",
    # The number columns to group on. Each is put on one scale first (z-scored), so
    # columns with big numbers do not decide the groups alone. Pick a handful of columns
    # that matter for how you would treat each group.
    "FEATURES": ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
    # The number of groups to make. Set it after you read the elbow and silhouette charts.
    "K": 3,
    # The group counts to try in those charts. range(2, 9) tries 2 to 8.
    # Widen it if the best silhouette sits at either end.
    "K_RANGE": range(2, 9),
    # k-means starts from random centre points, so one run can land on poor groups.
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
from dskit.cluster import segmentation as seg
from dskit.data import load_table

df = load_table(CONFIG["DATA"]).dropna(subset=CONFIG["FEATURES"]).reset_index(drop=True)
scaled = seg.scale_frame(df, CONFIG["FEATURES"])
n_init = settings.pick(3, CONFIG["N_INIT"])  # FAST mode, a quick check run, uses 3
print(f"{len(df):,} rows, {len(CONFIG['FEATURES'])} features")

# %% [markdown]
# ## Choose k

# %%
elbow = seg.elbow_data(scaled, [1, *CONFIG["K_RANGE"]], n_init=n_init)
silhouette = seg.silhouette_by_k(scaled, CONFIG["K_RANGE"], n_init=n_init)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
seg.elbow_plot(elbow, ax=axes[0])
axes[1].plot(silhouette["k"], silhouette["silhouette"], marker="o")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Mean silhouette score")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## k-means segments

# %%
labels = seg.kmeans_clusters(scaled, CONFIG["K"], n_init=n_init)
profile = seg.cluster_profile(df[CONFIG["FEATURES"]], labels)
profile

# %%
seg.profile_vs_overall(profile).round(2)

# %%
# k-means finds groups even in data with none. So compare with shuffled columns: each
# column keeps its values, but the links between columns are gone. If your data scores
# about the same, treat the groups as a convenient split, not a discovery.
# Stability: how alike the groups stay when k-means reruns on random 90% subsets
# (1 = the same groups, 0 = no more alike than chance).
rng = np.random.default_rng(settings.SEED)
shuffled = scaled.apply(lambda column: rng.permutation(column.to_numpy()))
check = {}
for name, data in {"your data": scaled, "shuffled columns": shuffled}.items():
    groups = seg.kmeans_clusters(data, CONFIG["K"], n_init=n_init)
    check[name] = {
        "silhouette": seg.silhouette_summary(data, groups).loc["overall"].item(),
        "stability": seg.stability("k-means", data, k=CONFIG["K"], seed=settings.SEED),
    }
pd.DataFrame(check).T.round(3)

# %% [markdown]
# ## Hierarchical clustering and agreement

# %%
tree = seg.hierarchical_linkage(scaled, method="ward")
seg.dendrogram_plot(tree, k=CONFIG["K"])
plt.show()
ward_labels = seg.cut_tree(tree, CONFIG["K"], index=scaled.index)
agreement = seg.cross_tab(labels, ward_labels)
agreement

# %%
seg.best_match_overlap(agreement)

# %%
seg.pca_cluster_scatter(scaled, labels)
plt.show()

# %%
# Compare the groups with the known groups, if you named a column.
if CONFIG["COMPARE_WITH"]:
    known = seg.cross_tab(labels, df[CONFIG["COMPARE_WITH"]], ("k-means", CONFIG["COMPARE_WITH"]))
    print(known.to_string())
