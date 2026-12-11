# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Group-by and pivot template
#
# Which groups have the highest values, and how far apart are they? A summary by group
# turns thousands of rows into a short table you can read at a glance. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set your data, the columns to group by,
# and the number to summarize. The demo summarizes diamond prices by cut and color.
#
# The steps:
# 1. Load the data and set each column's type, then tidy the text columns.
# 2. Add any calculated column you need.
# 3. Show each group's share of rows, and the top groups.
# 4. Build a summary table, and a pivot table with totals. A pivot table puts one
#    grouping column down the side and another across the top.
# 5. Describe the top rows in each group. This shows their range, not the rows
#    themselves.
# 6. Draw one chart.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/01-data-wrangling/city-payroll/`.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "diamonds",
    # The type (pandas calls it the dtype) of each column you use: "str" for text,
    # "float64" for numbers. Add a column here when pandas guesses its type wrong.
    # Columns not listed keep the type pandas guessed.
    "DTYPES": {
        "cut": "str",
        "color": "str",
        "clarity": "str",
        "price": "float64",
        "carat": "float64",
    },
    # New columns calculated from others, as new name: formula. Use {} for none.
    # A formula uses column names, like "price / carat".
    "DERIVED": {"price_per_carat": "price / carat"},
    # The column to group by. Its values become the pivot table's rows.
    "GROUP_BY": "cut",
    # The order of the groups in the chart, worst grade to best. Use [] for the table's
    # order. Capital and small letters count as the same, and a group that is not in
    # the chart is left out.
    "GROUP_ORDER": ["FAIR", "GOOD", "VERY GOOD", "PREMIUM", "IDEAL"],
    # A second column. Its values become the pivot table's columns.
    "COLUMNS": "color",
    # The number column to summarize.
    "VALUE": "price",
    # The calculation in each pivot cell, such as "median", "mean", or "sum".
    # The median (the middle value) ignores a few huge values; the mean does not.
    "PIVOT_AGG": "median",
    # The summary table, as output name: (column, calculation). "size" counts rows.
    "SUMMARY": {
        "price_mean": ("price", "mean"),
        "price_median": ("price", "median"),
        "price_per_carat_median": ("price_per_carat", "median"),
        "rows": ("price", "size"),
    },
    # How many of the largest rows per group to describe. Raise it for a wider view.
    "TOP_N": 10,
    # Groups with fewer rows than this are left out, because small groups give shaky
    # averages. Lower it if your table is small.
    "MIN_ROWS": 30,
}

# %%
import matplotlib.pyplot as plt

from dskit import settings
from dskit.data import load_table
from dskit.wrangle.aggregation import (
    apply_dtypes,
    normalize_text_columns,
    percent_of_total,
    pivot_with_totals,
    top_groups,
    top_n,
)

df = normalize_text_columns(apply_dtypes(load_table(CONFIG["DATA"]), CONFIG["DTYPES"]))
for name, expression in CONFIG["DERIVED"].items():
    df[name] = df.eval(expression)

group, value = CONFIG["GROUP_BY"], CONFIG["VALUE"]
min_rows = settings.pick(1, CONFIG["MIN_ROWS"])
print(f"{len(df):,} rows")
df.dtypes.to_frame("dtype").T

# %% [markdown]
# ## Shares and top groups

# %%
percent_of_total(df[group]).round(1).rename("% of rows").to_frame()

# %%
group_sizes = df.groupby(group).size()
big_enough = group_sizes[group_sizes >= min_rows].index
large = df[df[group].isin(big_enough)]
top_groups(large, group, value, agg="median", n=10).to_frame(f"median {value}")

# %% [markdown]
# ## Summary table
#
# A gap between groups can go with another column. In the demo, IDEAL has the lowest
# median price, and IDEAL diamonds also tend to be smaller (lower carat). Compare
# `price_per_carat_median` before you rank the groups.

# %%
summary = large.groupby(group).agg(**CONFIG["SUMMARY"])
summary.sort_values(summary.columns[0], ascending=False).round(2)

# %% [markdown]
# ## Pivot with totals

# %%
pivot = pivot_with_totals(large, value, group, CONFIG["COLUMNS"], aggfunc=CONFIG["PIVOT_AGG"])
pivot.round(1)

# %% [markdown]
# ## The top of each group
#
# `top_n` keeps the largest rows per group. `drop_zero=False` lets a zero count as a
# value like any other. You see a summary of them, not the rows.
# That keeps the output safe when the table is about people.

# %%
top_rows = top_n(large, value, n=CONFIG["TOP_N"], by=group, drop_zero=False)
top_rows.groupby(group)[value].agg(["size", "min", "median", "max"])

# %%
# Bars, not lines: the groups are categories, and a line would suggest a trend.
fig, ax = plt.subplots(figsize=(9, 5))
plot_data = pivot.drop(index="All", columns="All")
if CONFIG["GROUP_ORDER"]:
    # The text columns were upper-cased and trimmed above, so the order is too.
    order = [str(name).upper().strip() for name in CONFIG["GROUP_ORDER"]]
    absent = [name for name in order if name not in plot_data.index]
    if absent:
        print("in GROUP_ORDER but not in the chart (not in the data, or under MIN_ROWS):", absent)
    plot_data = plot_data.loc[[name for name in order if name in plot_data.index]]
plot_data.plot.bar(ax=ax, rot=0)
ax.set_xlabel(group)
ax.set_ylabel(f"{CONFIG['PIVOT_AGG']} {value}")
ax.set_title(f"{CONFIG['PIVOT_AGG']} {value} by {group} and {CONFIG['COLUMNS']}")
ax.legend(title=CONFIG["COLUMNS"], ncols=2, fontsize="small")
plt.tight_layout()
plt.show()
