# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Survey cleaning pipeline template
#
# Is your survey export clean enough to analyze? Typos, repeated replies, and ages like
# 999 quietly bend every result built on them. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It fixes these problems in a set order and shows what changed at each
# step.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Start with `DATA` and `KEYS`, then add
# rules for the columns you use. The demo cleans the 2017 Candy Hierarchy survey.
#
# The steps, in order:
# 1. Fix column names.
# 2. Tidy typed-in answers: merge spellings, and turn numbers stored as text into bands.
#    Unusable values go to a last `unknown` band.
# 3. Keep one row per person and only the columns you need.
# 4. Drop rows that miss a required answer, then fill the remaining gaps.
# 5. Compare data quality before and after, and preview the table in model-ready form.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/01-data-wrangling/candy-survey-cleaning/`.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet (a compact
    # table file), or Excel file. List the built-in names with
    # `uv run python -m dskit.doctor --datasets`. Change this first.
    "DATA": "candy_2017",
    # Broken characters in column names, as wrong -> right. These come from text saved
    # in the wrong character encoding. Use {} if your column names look fine.
    "COLUMN_FIXES": {"Õ": "'"},
    # Columns that identify one person. Repeat rows with the same values are dropped.
    # Set to None if your data has no ID column.
    "KEYS": ["Internal ID"],
    # Columns to remove because you will not use them. Free-text and ID columns are
    # common choices: they rarely help a summary or a model.
    "DROP": ["Internal ID", "Q5: STATE, PROVINCE, COUNTY, ETC", "Unnamed: 113"],
    # Rows missing any of these columns are dropped. List only answers you cannot do
    # without. Use [] for none.
    "REQUIRED": ["Q2: GENDER"],
    # Keep only rows whose value is in this list, per column. Use {} to keep all.
    # Use it to leave out answers too rare to study, like a group of five people.
    "KEEP_VALUES": {"Q2: GENDER": ["Male", "Female"]},
    # What to put in empty cells, per column. A name ending in "*" covers every
    # column that starts with that text. "SKIPPED" keeps a blank visible instead of
    # guessing what the person meant.
    "FILL": {
        "Q1: GOING OUT?": "SKIPPED",
        "Q6 | *": "SKIPPED",
        "Q10: DRESS": "SKIPPED",
        "Q11: DAY": "SKIPPED",
    },
    # Typed-in answers to tidy, per column. Each label lists the spellings that mean it
    # (written in lower case, matching ignores case). Anything not listed becomes OTHER.
    "CONSOLIDATE": {
        "Q4: COUNTRY": {
            "USA": [
                "usa",
                "us",
                "u.s.",
                "u.s.a.",
                "united states",
                "united states of america",
                "america",
                "the united states",
            ],
            "Canada": ["canada", "can"],
            "UK": ["uk", "united kingdom", "england", "scotland", "u.k."],
        },
    },
    # The label for answers that match no listed spelling, and for empty answers.
    "OTHER": "Other",
    # Number columns stored as text. Values outside lower..upper count as unusable.
    # Set the range to what is possible in real life, such as ages 0 to 100.
    # "bins" are the band edges, and "labels" names each band (one label per band).
    "NUMERIC": {
        "Q3: AGE": {
            "lower": 0,
            "upper": 100,
            "bins": [-float("inf"), 24, 39, 54, float("inf")],
            "labels": ["under 25", "25 to 39", "40 to 54", "55 and over"],
        },
    },
}

# %%
import pandas as pd

from dskit.data import load_table
from dskit.eda.summaries import data_quality, missing_table
from dskit.wrangle.cleaning import (
    bin_with_unknown,
    clean_column_names,
    coerce_numeric,
    consolidate_categories,
    dedupe_by_keys,
)

df = load_table(CONFIG["DATA"])
quality_log = {"raw": data_quality(df)}
print(df.shape)
missing_table(df).head(10)

# %% [markdown]
# ## Clean

# %%
df = clean_column_names(df, CONFIG["COLUMN_FIXES"])

for column, groups in CONFIG["CONSOLIDATE"].items():
    n_before = df[column].nunique()
    df[column] = consolidate_categories(
        df[column], groups, other=CONFIG["OTHER"], missing=CONFIG["OTHER"]
    )
    print(f"{column}: {n_before} distinct answers -> {df[column].nunique()}")

for column, rule in CONFIG["NUMERIC"].items():
    values = coerce_numeric(df[column], rule.get("lower"), rule.get("upper"))
    print(f"{column}: {int(values.isna().sum())} unusable answers go to 'unknown'")
    df[column] = bin_with_unknown(values, rule["bins"], rule["labels"], unknown_first=False)

quality_log["typed answers tidied"] = data_quality(df)

# %%
if CONFIG["KEYS"]:
    rows_before = len(df)
    # A row with a blank key is kept: two blanks are two unknown people, not one twice.
    df = dedupe_by_keys(df, CONFIG["KEYS"])
    print("repeated keys:", rows_before - len(df))
df = df.drop(columns=[column for column in CONFIG["DROP"] if column in df.columns])
quality_log["one row per person"] = data_quality(df)

# %%
if CONFIG["REQUIRED"]:  # with no list, dropna would drop a row for a gap in any column
    df = df.dropna(subset=CONFIG["REQUIRED"])
for column, allowed in CONFIG["KEEP_VALUES"].items():
    df = df[df[column].isin(allowed)]
quality_log["required answers"] = data_quality(df)

for name, fill_value in CONFIG["FILL"].items():
    if name.endswith("*"):
        prefix = name[:-1]
        columns = [column for column in df.columns if column.startswith(prefix)]
    else:
        columns = [name]
    df[columns] = df[columns].fillna(fill_value)

df = df.reset_index(drop=True)
quality_log["clean"] = data_quality(df)

# %% [markdown]
# ## Before and after
#
# "duplicate rows" can grow after cleaning. Once IDs are dropped and gaps are filled,
# different people who gave the same answers look identical. The key check above
# counts real repeats.

# %%
quality_table = pd.DataFrame(quality_log).T
count_columns = ["rows", "columns", "duplicate rows", "missing cells"]
quality_table[count_columns] = quality_table[count_columns].astype(int)
quality_table

# %%
# Anything still missing needs a FILL rule or a REQUIRED entry.
missing_table(df)

# %%
for column in list(CONFIG["CONSOLIDATE"]) + list(CONFIG["NUMERIC"]):
    print(df[column].value_counts().sort_index(), end="\n\n")

# %% [markdown]
# ## Model-ready preview
#
# Models need numbers, so each text column becomes a set of 0/1 columns, one per answer.
# This is called [one-hot encoding](../../docs/glossary.md#fitting). For a real model,
# do this inside a scikit-learn
# [pipeline](../../docs/glossary.md#splitting-and-validation), as the worked example
# does. A pipeline is a chain of steps that learns only from the training rows. That
# keeps the [test rows](../../docs/glossary.md#splitting-and-validation) unseen, so the
# test score stays honest.

# %%
encoded = pd.get_dummies(df, drop_first=True, dtype=int)
print(f"{df.shape[1]} columns -> {encoded.shape[1]} after one-hot encoding")
encoded.iloc[:5, :10]
