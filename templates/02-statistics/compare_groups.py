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
# Does a number really differ between groups, or is the gap only chance? Two samples
# almost never have the same average, even when the groups are alike. A
# [hypothesis test](../../docs/glossary.md#statistics) tells you whether the gap you see
# is bigger than chance would usually give. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top): your data, the group column, and the number column. Then run every cell
# from the top. The demo compares flipper length across penguin species.
#
# The steps:
# 1. Summarize each group and draw a box plot.
# 2. Check the test's [assumptions](../../docs/glossary.md#statistics), the conditions
#    it relies on. Is each group roughly bell-shaped (normal)? Do the groups have a
#    similar spread (variance)? A group of 30 or more rows with mild
#    [skew](../../docs/glossary.md#statistics), a longer tail on one side, counts as
#    normal enough. This holds even if the Shapiro-Wilk check flags it.
# 3. Treat the suggested test as a guide for exploration. For bell-shaped groups it
#    compares averages: [Welch's t-test](../../docs/glossary.md#statistics) for two
#    groups, ANOVA for more groups with a similar spread, and Welch's ANOVA for more
#    groups whose spreads differ. For groups that are not bell-shaped it uses a rank
#    test, Mann-Whitney or Kruskal-Wallis. A rank test asks whether one group tends to
#    have larger values.
#    You also get the [effect size](../../docs/glossary.md#statistics), which says how
#    big the difference is.
# 4. Check the other test too. Means and ranks answer different questions.
#    Decide which one matters before you read the results. Use independent rows.
#    Repeated measurements on the same person need a paired analysis.
# 5. For three or more groups, read `p_adj` for each pair. Plain ANOVA uses Tukey's
#    test. Welch's ANOVA uses Welch's t-test for pairs. Kruskal-Wallis uses Mann-Whitney
#    for pairs. Both alternatives use the [Holm correction](../../docs/glossary.md#statistics)
#    to limit false alarms across the pairs.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/02-statistics/hypothesis-testing-cookbook/`.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "penguins",
    # The column that says which group each row is in.
    "GROUP": "species",
    # The number column to compare across groups.
    "VALUE": "flipper_length_mm",
    # The cut-off for calling a difference significant. The p-value is how often a gap
    # this big or bigger would appear by chance alone. A p-value below ALPHA counts as
    # significant. Keep 0.05 unless your field or team uses another value.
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
test_results = compare_groups(df, group, value, alpha=CONFIG["ALPHA"])
test_results["normality"]

# %%
print(test_results["equal_variance"])
print()
print("Chosen test:")
print(test_results["chosen"])
print()
print("Alternative test, for comparison:")
print(test_results["alternative"])

# %%
# Pairwise comparisons, for three or more groups only.
if "posthoc_note" in test_results:
    print(test_results["posthoc_note"])
test_results.get("posthoc", "two groups: no pairwise follow-up needed")
