# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Multi-sheet Excel template
#
# How do you get one usable table out of a workbook with many sheets? Real exports
# often spread one story across sheets, with messy names and text codes. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It loads every sheet, tidies the names, joins two sheets, and turns
# codes into numbers.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA` to your workbook, then name the
# sheets and columns each step uses. The demo uses a reality-show workbook. If the real
# one is not on your computer, it uses
# [stand-in data](../../docs/glossary.md#data-and-set-up) instead. These are invented
# rows of the same shape, and their numbers mean nothing.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/01-data-wrangling/reality-show-winners/`.

# %%
CONFIG = {
    # Your workbook: a built-in dataset name or a path to an .xlsx file. Change this
    # first.
    "DATA": "survivor",
    # The summary to build from one sheet. Write sheet and column names in their tidied
    # form: lower case, with underscores for spaces.
    # "by" lists the columns to group on. Each "aggs" entry is
    # new column name: (source column, calculation). Run the first cell to see the
    # names.
    "SUMMARY": {
        "sheet": "jury_votes",
        "by": ["season", "finalist_id"],
        "aggs": {"votes": ("vote", "sum"), "jurors": ("vote", "count")},
    },
    # The sheet to join the summary to. "left_on" names the summary's matching columns,
    # "right_on" the other sheet's. "columns" are the ones to bring in. "inner" keeps
    # only rows that match on both sides; "left" keeps every summary row.
    "MERGE": {
        "sheet": "season_summary",
        "left_on": ["season", "finalist_id"],
        "right_on": ["season", "winner_id"],
        "columns": ["season", "season_name", "winner_id"],
        "how": "inner",
    },
    # A text code column where each letter position means something (like "ENFP").
    # It is turned into numbers three ways. Point it at any short code column you have.
    "CATEGORICAL": {
        "sheet": "castaway_details",
        "column": "personality_type",
        # The letter that counts as 1 at each position.
        "positives": "ENFP",
        # A name for each position's new column.
        "component_names": ["extrovert", "intuitive", "feeling", "perceiving"],
    },
    # A number column to sort into bands. "bins" are the band edges, and "labels"
    # names each band (one label per band).
    "BANDS": {
        "sheet": "castaways",
        "column": "age",
        "bins": [0, 29, 39, 49, float("inf")],
        "labels": ["under 30", "30s", "40s", "50 and over"],
    },
}

# %%
import matplotlib.pyplot as plt
import pandas as pd

from dskit.data import load_table
from dskit.data.registry import names as registered
from dskit.wrangle.merging import normalize_names, split_and_encode_letters

if CONFIG["DATA"] in registered():
    workbook = load_table(CONFIG["DATA"])
else:
    workbook = load_table(CONFIG["DATA"], sheet_name=None)
sheets = normalize_names(workbook)

overview = {}
for name, sheet in sheets.items():
    overview[name] = {"rows": len(sheet), "columns": ", ".join(sheet.columns[:8])}
pd.DataFrame(overview).T

# %% [markdown]
# ## Summarize one sheet and join it to another

# %%
summary_spec = CONFIG["SUMMARY"]
summary_sheet = sheets[summary_spec["sheet"]]
summary = summary_sheet.groupby(summary_spec["by"]).agg(**summary_spec["aggs"]).reset_index()

merge_spec = CONFIG["MERGE"]
joined = summary.merge(
    sheets[merge_spec["sheet"]][merge_spec["columns"]],
    left_on=merge_spec["left_on"],
    right_on=merge_spec["right_on"],
    how=merge_spec["how"],
)
print(f"summary rows: {len(summary):,}; after the join: {len(joined):,}")
joined.head(10)

# %% [markdown]
# ## Turn a text column into numbers, three ways
#
# Models need numbers. Each way below suits a different need:
# - One number per code: compact, but a model may read 3 as "more than" 2.
# - One 0/1 column per code
#   ([one-hot encoding](../../docs/glossary.md#fitting)): no false order, but many
#   columns.
# - One 0/1 column per letter: keeps the meaning of each letter, in few columns.

# %%
code_spec = CONFIG["CATEGORICAL"]
codes = sheets[code_spec["sheet"]][code_spec["column"]]

# 1. One whole number per code. Missing values get the next number, so no row is lost.
# That number is a label, not a size.
sorted_codes = sorted(codes.dropna().unique())
mapping = {code: number for number, code in enumerate(sorted_codes, start=1)}
as_integer = codes.map(mapping).fillna(len(mapping) + 1).astype(int)

# 2. One 0/1 column per code (one-hot). The first code is dropped and becomes the
# reference that the others are compared with. A missing code gets its own column, so
# it is not mistaken for the reference.
as_dummies = pd.get_dummies(codes, prefix=code_spec["column"], dtype=int, dummy_na=True)
as_dummies = as_dummies.iloc[:, 1:]

# 3. One 0/1 column per letter position. A missing code stays missing (<NA>).
as_components = split_and_encode_letters(
    codes, code_spec["positives"], code_spec["component_names"]
)

print(f"integer: 1 column ({len(mapping)} codes); dummies: {as_dummies.shape[1]} columns; "
      f"components: {as_components.shape[1]} columns")  # fmt: skip
pd.concat([codes, as_integer.rename("code"), as_components], axis=1).head()

# %%
known = as_components.dropna()
(known.mean() * 100).round(1).to_frame("% with the positive letter")

# %% [markdown]
# ## Band a numeric column

# %%
band_spec = CONFIG["BANDS"]
banded = sheets[band_spec["sheet"]][[band_spec["column"]]].copy()
banded["band"] = pd.cut(
    banded[band_spec["column"]], bins=band_spec["bins"], labels=band_spec["labels"], right=True
)
band_share = banded["band"].value_counts(normalize=True).sort_index() * 100

fig, ax = plt.subplots(figsize=(7, 4))
ax.bar(band_share.index.astype(str), band_share.to_numpy(), color="tab:blue")
ax.set_xlabel(band_spec["column"])
ax.set_ylabel("% of rows")
ax.set_title(f"{band_spec['column']} bands in {band_spec['sheet']}")
plt.tight_layout()
plt.show()
