# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Multi-table join template
#
# How do you combine several related tables into one without losing or copying rows by
# mistake? A bad join changes every total after it, and nothing warns you. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It joins the tables one at a time and checks every key on the way. A
# key is the column that links one table to another, such as an ID.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your tables, the joins in order, and the summary you want. Then run
# every cell from the top. The demo follows the LEGO catalog from inventory lines to
# sets, themes, and colors, then counts pieces by color.
#
# The steps:
# 1. Load the tables and filter each one *before* joining.
# 2. Join the tables one by one. The log shows the row count and key match after each
#    join.
# 3. Summarize the result.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/01-data-wrangling/lego-catalogue/`.

# %%
CONFIG = {
    # Your tables. Use a built-in dataset name, or a dict of
    # {"table_name": "path/to/file.csv", ...}.
    "TABLES": "lego",
    # Row filters to apply before joining, as table name: pandas query. Use {} for none.
    # Filtering first keeps the joins small and fast.
    "FILTERS": {"inventories": "version == 1"},
    # The table to start from. This is usually the most detailed one.
    "START": "inventory_parts",
    # The joins, in order. Each one needs:
    # - "table": the table to join in.
    # - "left_on": the key column in the table built so far.
    # - "right_on": the key column in the new table. Leave it out if it matches left_on.
    # - "how": "inner" (the default) keeps only rows that match. "left" keeps every row.
    # - "columns": the columns to bring in from the new table, key included.
    # - "suffix": added to a column name that already exists, such as "name".
    # - "validate" (optional): "many_to_one" stops with an error if the new table's key
    #   repeats.
    "JOINS": [
        {
            "table": "inventories",
            "left_on": "inventory_id",
            "right_on": "id",
            "columns": ["id", "set_num"],
            "suffix": "_inventory",
        },
        {"table": "sets", "left_on": "set_num", "columns": ["set_num", "name", "year", "theme_id"]},
        {
            "table": "themes",
            "left_on": "theme_id",
            "right_on": "id",
            "columns": ["id", "name"],
            "suffix": "_theme",
        },
        {
            "table": "colors",
            "left_on": "color_id",
            "right_on": "id",
            "columns": ["id", "name"],
            "suffix": "_color",
        },
    ],
    # The final summary: group by these columns of the joined table.
    "GROUP_BY": ["name_color"],
    # The number column to summarize.
    "VALUE": "quantity",
    # The calculation, such as "sum", "mean", or "count". The share of the total is
    # shown only for "sum", "count", and "size", whose group values add up to a total.
    "AGG": "sum",
    # How many of the largest groups to show.
    "TOP": 15,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd

from dskit import settings
from dskit.data import load_table
from dskit.wrangle.merging import chain_merge

if isinstance(CONFIG["TABLES"], str):
    tables = dict(load_table(CONFIG["TABLES"]))
else:
    tables = {name: load_table(path) for name, path in CONFIG["TABLES"].items()}

for name, query in CONFIG["FILTERS"].items():
    tables[name] = tables[name].query(query)

sizes = {
    name: {"rows": len(table), "columns": len(table.columns)} for name, table in tables.items()
}
pd.DataFrame(sizes).T

# %% [markdown]
# ## Join
#
# The log shows the row count after every join. A drop means some keys found no match.
# A rise means a key appears more than once in the new table, so rows were copied.
# `matched_share` is the share of rows whose key found a match. `right_key_unique` says
# whether the new table's key is unique. `left_missing_keys` counts the rows whose key
# was missing before the join. pandas matches a missing key to a missing key in the new
# table, so check those rows before you trust their match.
#
# In the demo, the inventories step drops rows because FILTERS keeps only version 1.
# The sets step drops minifigure inventories, whose set_num is a fig- number.

# %%
joined, join_log = chain_merge(tables, CONFIG["START"], CONFIG["JOINS"])
print(f"{len(joined):,} rows, {len(joined.columns)} columns")
join_log

# %%
joined.head()

# %% [markdown]
# ## Summarize

# %%
summary = (
    joined.groupby(CONFIG["GROUP_BY"])[CONFIG["VALUE"]]
    .agg(CONFIG["AGG"])
    .sort_values(ascending=False)
)
top_groups = summary.to_frame()
# A share of the total only means something when the group values add up to the total.
additive = CONFIG["AGG"] in {"sum", "count", "size"}
if additive:
    top_groups["share_%"] = summary / summary.sum() * 100
top_groups = top_groups.head(CONFIG["TOP"])
if settings.FAST:
    print("FAST mode: a small sample or stand-in data")
top_groups.round(2)

# %%
fig, ax = plt.subplots(figsize=(8, 0.35 * len(top_groups) + 1.5))
# A group made of several columns shows as "first / second".
labels = top_groups.index.map(
    lambda key: " / ".join(map(str, key)) if isinstance(key, tuple) else str(key)
)
shown = "share_%" if additive else CONFIG["VALUE"]
ax.barh(labels[::-1], top_groups[shown].iloc[::-1], color="tab:blue")
ax.set_xlabel(f"% of total {CONFIG['VALUE']}" if additive else f"{CONFIG['AGG']} {CONFIG['VALUE']}")
ax.set_title(f"{CONFIG['AGG']} of {CONFIG['VALUE']} by {', '.join(CONFIG['GROUP_BY'])}")
plt.tight_layout()
plt.show()
