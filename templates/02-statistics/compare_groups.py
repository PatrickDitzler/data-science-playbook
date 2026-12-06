# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Compare-groups template
#
# Does a number really differ between groups, or is the gap just chance? Two samples
# almost never have the same average, even when the groups are alike. A statistical
# test tells you whether the gap you see is bigger than chance would usually give.
#
# Edit only the `CONFIG` cell: your data, the group column and the number column. Then
# run every cell from the top. The demo compares flipper length across penguin species.
#
# The steps:
# 1. Summarise each group and draw a box plot.
# 2. Check the test's assumptions. Is each group roughly bell-shaped (normal)? Do the
#    groups have a similar spread (variance)? A group of 30 or more rows with mild skew
#    counts as normal enough, even if the Shapiro-Wilk check flags it.
# 3. Run the test that fits. The notebook picks it for you. For bell-shaped groups it
#    compares averages: Welch's t-test for two groups, ANOVA for more groups with a
#    similar spread. Otherwise it uses a rank test, Mann-Whitney or Kruskal-Wallis. A
#    rank test asks whether one group tends to have larger values.
#    You also get the effect size, which says how big the difference is.
# 4. Run the other test too, so you can see if the answer depends on the choice.
# 5. For three or more groups, compare every pair with Tukey's test. It keeps the chance
#    of a false alarm low, even across many pairs.
#
# Worked example: `examples/02-statistics/hypothesis-testing-cookbook/`.
#
# This notebook runs on the CPU; its libraries do not use a GPU.

# %%
CONFIG = {
    # Your data. Use a built-in dataset name (list them with `uv run python -m dskit.doctor --datasets`)
    # or a path to your own CSV, Parquet or Excel file. Change this first.
    "DATA": "penguins",
    # The column that says which group each row is in.
    "GROUP": "species",
    # The number column to compare across groups.
    "VALUE": "flipper_length_mm",
    # The cut-off for calling a difference significant. The p-value is how often a gap
    # at least this big would appear by chance if the groups were really alike. A p-value below
    # ALPHA counts as significant. Keep 0.05 unless your field or team uses another value.
    "ALPHA": 0.05,
}

# %%
import matplotlib.pyplot as plt

from dskit.data import load_table
from dskit.eda.plots import box_by_group
from dskit.stats.tests import compare_groups

df = load_table(CONFIG["DATA"]).dropna(subset=[CONFIG["GROUP"], CONFIG["VALUE"]])
group, value = CONFIG["GROUP"], CONFIG["VALUE"]
print(f"{len(df):,} rows, {df[group].nunique()} groups")
df.groupby(group, observed=True)[value].describe()

# %%
box_by_group(df, group, value)
plt.title(f"{value} by {group}")
plt.show()

# %% [markdown]
# ## Assumption checks and test

# %%
result = compare_groups(df, group, value, alpha=CONFIG["ALPHA"])
result["normality"]

# %%
print(result["equal_variance"])
print()
print("Chosen test:")
print(result["chosen"])
print()
print("Alternative test, for comparison:")
print(result["alternative"])

# %%
# Pairwise comparisons, for three or more groups only.
result.get("posthoc", "two groups: no pairwise follow-up needed")
