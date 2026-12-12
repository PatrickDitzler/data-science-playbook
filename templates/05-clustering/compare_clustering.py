# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Compare clustering methods template
#
# Which way of finding groups gives groups you can trust on your data? Finding groups of
# similar rows without a target is called
# [clustering](../../docs/glossary.md#patterns-time-and-text). Each method has its own
# idea of what a group is, and every method returns groups, even from noise. Running
# several side by side shows which groups hold up. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run top to bottom. Set `DATA` and `FEATURES` first. The demo groups
# penguins by their body measurements.
#
# The steps:
# 1. Put every column on the same scale, so no column wins only because its numbers are
#    big.
# 2. Run each method and score it. The scores are the groups found, the rows left
#    without a group, the
#    [silhouette score](../../docs/glossary.md#patterns-time-and-text), and
#    [stability](../../docs/glossary.md#patterns-time-and-text). Silhouette says how
#    well separated the groups are, from -1 to 1. Stability says how much the groups
#    change when you rerun on 90% of the rows.
# 3. Draw the groups side by side.
# 4. Describe the groups of the method you pick in the original units.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/05-clustering/choosing-a-method/`.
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
    # The number columns that describe each row. Rows are grouped by how alike these
    # are.
    "FEATURES": ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
    # Which methods to try. Drop one to save time.
    # - "k-means": puts each row with the nearest of k center points.
    # - "hierarchical": merges the closest rows step by step.
    # - "gaussian mixture": fits k overlapping bell-shaped clouds.
    # - "density": groups crowded areas and leaves lone rows without a group. It finds
    #   its own number of groups.
    "METHODS": ["k-means", "hierarchical", "gaussian mixture", "density"],
    # How many groups to ask for. Try two or three values and compare the tables.
    "N_GROUPS": 3,
    # The method whose groups you describe at the end. Choose it from the pictures and
    # the table, not from the highest score.
    "DESCRIBE": "k-means",
}

# %%
import matplotlib.pyplot as plt
import numpy as np

from dskit import settings
from dskit.cluster import segmentation
from dskit.data import load_table
from dskit.data.validation import exploration_rows

table = load_table(CONFIG["DATA"])
df = exploration_rows(
    table,
    CONFIG["FEATURES"],
    drop_incomplete=CONFIG["DATA"] == "penguins" or CONFIG["DROP_INCOMPLETE"],
)
scaled = segmentation.scale_frame(df, CONFIG["FEATURES"])
print(f"{len(df):,} rows, {len(CONFIG['FEATURES'])} columns")
print(f"rows dropped for gaps in FEATURES: {len(table) - len(df):,} of {len(table):,}")

# %% [markdown]
# ## Score each method
#
# Higher silhouette means tighter, better separated groups. Stability near 1 means the
# same rows end up together when you rerun the method. Consider how much change
# your decision can tolerate. Even shuffled columns reach 0.98 in `examples/05-clustering/workforce-segments/`. So the second
# table scores the same methods on your columns after shuffling each one on its own.
# If a method scores about the same there, its groups may come from the shape of single
# columns, not from real groups.

# %%
labels_by_method, scores = segmentation.compare_methods(
    scaled,
    k=CONFIG["N_GROUPS"],
    methods=CONFIG["METHODS"],
    runs=settings.pick(3, 5),  # reruns per method for the stability score
    seed=settings.SEED,
)
scores

# %%
# Shuffling keeps every column's values but breaks the links between columns.
rng = np.random.default_rng(settings.SEED)
shuffled = scaled.apply(lambda column: rng.permutation(column.to_numpy()))
_, shuffled_scores = segmentation.compare_methods(
    shuffled,
    k=CONFIG["N_GROUPS"],
    methods=CONFIG["METHODS"],
    runs=settings.pick(3, 5),
    seed=settings.SEED,
)
shuffled_scores.rename_axis("on shuffled columns")

# %%
fig, axes = plt.subplots(
    1, len(labels_by_method), figsize=(4 * len(labels_by_method), 4), squeeze=False
)
for ax, (method, groups) in zip(axes[0], labels_by_method.items(), strict=True):
    segmentation.plot_groups(scaled, groups, ax=ax, title=method)
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Describe the groups
#
# This section uses the method named in `DESCRIBE`. The scores alone can pick the wrong
# method: on curved groups, k-means scores best and is still wrong
# (`examples/05-clustering/choosing-a-method/`). Look at the averages and ask: would you
# treat these groups differently? If not, the groups are not useful, however good the
# scores look.

# %%
print(f"Describing the groups from: {CONFIG['DESCRIBE']}")
segmentation.cluster_profile(df[CONFIG["FEATURES"]], labels_by_method[CONFIG["DESCRIBE"]])
