# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Recipes: group-by chains and multi-level indexes
#
# How does a number change from group to group, and within each group? Most everyday
# questions ("which airport has the worst delays, and in which month?") are a group-by.
# These short recipes show the pandas way to answer them.
#
# Each recipe is one pandas chain: a series of steps joined with dots. If you know R,
# this matches a dplyr `filter |> group_by |> summarise |> arrange` pipeline. Grouping
# by two columns gives a two-level row index (a multi-index). The later recipes show
# how to work with it.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your data, the two grouping columns, and the numbers to summarize. The
# demo uses every 2013 departure from the three New York airports.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "nycflights13",
    # The main column to group by.
    "GROUP": "origin",
    # A second column to group by. The two-level index recipes use it.
    "SUBGROUP": "month",
    # The number column to summarize.
    "VALUE": "dep_delay",
    # A second number column, used in some recipes.
    "OTHER_VALUE": "distance",
    # Which rows to keep in recipes 1 and 3, as a pandas query. A query is a condition
    # in plain column names, like "distance > 1000". Match it to your own columns.
    "ROW_FILTER": "carrier in ['UA', 'B6', 'EV']",
    # How many top rows to show within each group.
    "TOP_N": 3,
    # Recipe 7 counts the groups whose average VALUE is above this number. Pick a
    # value that matters in your data's units.
    "THRESHOLD": 12,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from dskit.data import load_table

df = load_table(CONFIG["DATA"])
# Short names for the CONFIG columns, used in every recipe below.
group, subgroup = CONFIG["GROUP"], CONFIG["SUBGROUP"]
value, other_value = CONFIG["VALUE"], CONFIG["OTHER_VALUE"]
print(df.shape)

# %% [markdown]
# ## 1. Filter, select, sort, take the top rows

# %%
(
    df.query(CONFIG["ROW_FILTER"])
    .loc[:, [group, subgroup, value, other_value]]
    .sort_values(value, ascending=False)
    .head(8)
)

# %% [markdown]
# ## 2. One summary per group
#
# Missing values are skipped by default, like `na.rm = TRUE` in R.

# %%
df.groupby(group)[value].median().round(2).to_frame(f"median_{value}")

# %% [markdown]
# ## 3. Add a derived column inside the chain
#
# `assign` takes a function of the table so far, so it works in the middle of a chain.

# %%
(
    df.query(CONFIG["ROW_FILTER"])
    .assign(gap_to_mean=lambda rows: (rows[value] - rows[value].mean()).round(2))
    .loc[:, [group, value, "gap_to_mean"]]
    .head(4)
)

# %% [markdown]
# ## 4. Several named summaries, then a column computed from them
#
# Write each summary as `new_name=(column, function)`. This gives plain, readable
# column names.

# %%
(
    df.groupby([group, subgroup])
    .agg(mean_value=(value, "mean"), median_value=(value, "median"))
    .round(1)
    .assign(diff_value=lambda table: (table["mean_value"] - table["median_value"]).abs().round(1))
    .sort_values("diff_value", ascending=False)
    .head(5)
)

# %% [markdown]
# ## 5. Spread relative to the center: coefficient of variation per group
#
# The [standard deviation](../../docs/glossary.md#statistics) (std) measures how far
# values typically sit from the average.
# The coefficient of variation (cv) is the std divided by the average. It lets you
# compare spread across groups whose averages differ a lot. It only makes sense for a
# column whose values are all positive, such as a distance.

# %%
(
    df.groupby(subgroup)[other_value]
    .agg(["mean", "median", "std"])
    .assign(cv=lambda table: table["std"] / table["mean"])
    .round({"mean": 1, "median": 1, "std": 1, "cv": 3})
    .sort_values("cv", ascending=False)
    .head(6)
)

# %% [markdown]
# ## 6. Top and bottom rows: overall and within each group
#
# `nsmallest` and `nlargest` match R's `slice_min` and `slice_max`. For the top rows
# within each group, sort once and take the first rows of every group.

# %%
df.nsmallest(5, value)[[group, subgroup, value]]

# %%
(
    df.sort_values(other_value, ascending=False)
    .groupby(group)
    .head(CONFIG["TOP_N"])
    .loc[:, [group, subgroup, other_value]]
    .sort_values([group, other_value], ascending=[True, False])
)

# %% [markdown]
# ## 7. Keep or count groups by a group-level condition
#
# `filter` keeps every row of the groups that pass the test.

# %%
group_means = df.groupby(group)[value].mean()
print(
    f"groups with mean {value} above {CONFIG['THRESHOLD']}:",
    int((group_means > CONFIG["THRESHOLD"]).sum()),
)

kept = df.groupby(group).filter(lambda part: part[value].mean() > CONFIG["THRESHOLD"])
print("rows kept:", len(kept), "of", len(df))

# %% [markdown]
# ## 8. Group-wise transforms keep the original shape
#
# `transform` returns one value per row. So you can compare each row with its group.
# A row with no value is left out of the share, so it does not count as "not above".

# %%
(
    df.assign(
        group_mean=lambda rows: rows.groupby(group)[value].transform("mean"),
        above_group_mean=lambda rows: (
            (rows[value] > rows["group_mean"]).astype(float).where(rows[value].notna())
        ),
    )
    .groupby(group)["above_group_mean"]
    .mean()
    .round(3)
    .to_frame("share above own group's mean")
)

# %% [markdown]
# ## 9. A multi-level index from two grouping keys

# %%
by_two = df.groupby([group, subgroup])[value].mean().round(2)
print(by_two.index.names, by_two.index.nlevels)
by_two.head(8)

# %% [markdown]
# ### Select by level
#
# `xs` picks one value at one level. `pd.IndexSlice` picks ranges on several levels.

# %%
first_group = by_two.index.get_level_values(group)[0]
by_two.xs(first_group, level=group).head()

# %%
subgroups = sorted(by_two.index.get_level_values(subgroup).unique())[:3]
by_two.loc[pd.IndexSlice[:, subgroups]]

# %% [markdown]
# ### Reshape: unstack to a table, stack back to a long series

# %%
wide = by_two.unstack(subgroup)
wide

# %%
long = wide.stack()
print("round trip equal:", long.sort_index().equals(by_two.dropna().sort_index()))

# %%
fig, ax = plt.subplots(figsize=(min(1.0 * wide.shape[1] + 3, 16), 0.6 * len(wide) + 2))
sns.heatmap(wide, annot=True, fmt=".1f", cmap="viridis", ax=ax)
ax.set_title(f"Mean {value} by {group} and {subgroup}", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Swap and sort levels, aggregate by level

# %%
by_two.swaplevel().sort_index().head(6)

# %%
# Summarize over one level of the index. Here, this averages the subgroup averages.
by_two.groupby(level=group).mean().round(2)

# %%
# Turn the index back into ordinary columns.
by_two.reset_index().head()

# %% [markdown]
# ## 10. Pivot tables with totals, and cross-tabulations

# %%
pivot = pd.pivot_table(
    df, index=group, columns=subgroup, values=value, aggfunc="mean", margins=True
)
pivot.round(1)

# %%
# Share of rows in each subgroup, within each group. Each row adds up to 1.
pd.crosstab(df[group], df[subgroup], normalize="index").round(3)
