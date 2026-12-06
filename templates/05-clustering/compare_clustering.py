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
# Which way of finding groups gives groups you can trust on your data? Each method has
# its own idea of what a group is, and every method returns groups, even from noise.
# Running several side by side shows which groups hold up.
#
# Edit only the `CONFIG` cell, then run top to bottom. Set `DATA` and `FEATURES` first.
# The demo groups penguins by their body measurements.
#
# Steps:
#
# 1. Put every column on the same scale, so no column wins just by having big numbers.
# 2. Run each method and score it: groups found, rows left without a group, the
#    silhouette score (how well separated the groups are, from -1 to 1) and stability
#    (how much the groups change when you rerun on 90% of the rows).
# 3. Draw the groups side by side.
# 4. Describe the groups of the method you pick in the original units.
#
# Worked example: `examples/05-clustering/choosing-a-method/`.
#
# This notebook runs on the CPU; its libraries do not use a GPU.

# %%
CONFIG = {
    # Your data. Use a built-in dataset name (list them with `uv run python -m dskit.doctor --datasets`)
    # or a path to your own CSV, Parquet or Excel file.
    "DATA": "penguins",
    # The number columns that describe each row. Rows are grouped by how alike these are.
    "FEATURES": ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
    # Which methods to try. Drop one to save time.
    # - "k-means": puts each row with the nearest of k centre points.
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

from dskit import settings
from dskit.cluster import segmentation as seg
from dskit.data import load_table

df = load_table(CONFIG["DATA"]).dropna(subset=CONFIG["FEATURES"]).reset_index(drop=True)
scaled = seg.scale_frame(df, CONFIG["FEATURES"])
print(f"{len(df):,} rows, {len(CONFIG['FEATURES'])} columns")

# %% [markdown]
# ## Score each method
#
# Higher silhouette means tighter, better separated groups. Stability near 1 means the
# same rows end up together when you rerun the method. Below about 0.8, do not act on
# the groups. A high score is needed but not enough. Shuffled columns, which hold no
# groups, reach 0.98 in `examples/05-clustering/workforce-segments/`.

# %%
labels, table = seg.compare_methods(
    scaled,
    k=CONFIG["N_GROUPS"],
    methods=CONFIG["METHODS"],
    runs=settings.pick(3, 5),  # reruns per method for the stability score
    seed=settings.SEED,
)
table

# %%
fig, axes = plt.subplots(1, len(labels), figsize=(4 * len(labels), 4), squeeze=False)
for ax, (method, groups) in zip(axes[0], labels.items(), strict=True):
    seg.plot_groups(scaled, groups, ax=ax, title=method)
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
seg.cluster_profile(df[CONFIG["FEATURES"]], labels[CONFIG["DESCRIBE"]])
