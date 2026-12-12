# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Coded survey recoding template
#
# What does a coded survey really say about the population? Many surveys store answers
# as number codes. For example, 1 = "Excellent", 7777 = "don't know", and 9000 + kg
# for a weight given in kilograms. Read a code as a number and "don't know" becomes a
# weight of 7,777 pounds. This [template](../../docs/glossary.md#data-and-set-up) is a
# notebook you copy and point at your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Describe each column's codes once in `CODEBOOK`, copied from the survey's
# own [codebook](../../docs/glossary.md#data-and-set-up) (the document that explains
# every code). The notebook then:
# 1. reports how many answers are usable,
# 2. turns the codes into real values,
# 3. removes extreme values (outliers) per measurement,
# 4. summarizes the result, with and without survey weights.
#
# The demo uses the 2021 BRFSS (Behavioral Risk Factor Surveillance System), a large
# yearly US health survey.
#
# Each codebook entry can use these keys. All are optional.
# - `map`: code -> value.
# - `ranges`: a list of `(low, high, convert)`. `convert` turns the codes in that range
#   into values.
# - `missing`: codes that mean no real answer, such as "don't know" or "refused".
# - `categories` and `ordered`: the answer labels, in order, for a ranked answer.
#
# Codes that no rule covers become missing.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/02-statistics/blood-pressure-survey/`.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "brfss_2021",
    # How to read each coded column. Copy the codes from the survey's codebook.
    "CODEBOOK": {
        # General health: 1 excellent to 5 poor. 7 is don't know, 9 is refused.
        "GENHLTH": {
            "map": {1: "Excellent", 2: "Very good", 3: "Good", 4: "Fair", 5: "Poor"},
            "categories": ["Excellent", "Very good", "Good", "Fair", "Poor"],
            "ordered": True,
            "missing": [7, 9],
        },
        # Years since the last routine check-up. 1 is within a year, 4 is 5+ years, 8 is
        # never.
        "CHECKUP1": {
            "map": {1: "< 1 year", 2: "1-2 years", 3: "2-5 years", 4: "5+ years", 8: "Never"},
            "categories": ["< 1 year", "1-2 years", "2-5 years", "5+ years", "Never"],
            "ordered": True,
            "missing": [7, 9],
        },
        # Fruit eaten, turned into times per day. 1xx is per day, 2xx per week, 3xx per
        # month. 300 means less than monthly, 555 means never.
        "FRUIT2": {
            "map": {555: 0, 300: 1 / 60},
            "ranges": [
                (101, 199, lambda code: code - 100),
                (201, 299, lambda code: (code - 200) / 7),
                (301, 399, lambda code: (code - 300) / 30),
            ],
            "missing": [777, 999],
        },
        # Weight in pounds, or 9000 + kilograms. Kilograms are turned into pounds.
        "WEIGHT2": {
            "ranges": [
                (50, 776, lambda code: code),
                (9023, 9352, lambda code: ((code - 9000) * 2.20462).round()),
            ],
            "missing": [7777, 9999],
        },
    },
    # How to remove extreme values (outliers) in each number column. Give a (low, high)
    # range you trust, or None to keep every value. "auto" lets the notebook pick a
    # cut-off (a fence). A range from the codebook or common sense beats "auto". The
    # worked example shows that "auto" removes real heavy people from WEIGHT2.
    "OUTLIERS": {"FRUIT2": (0, 8), "WEIGHT2": None},
    # Used by "auto". Skew measures how lopsided the values are (0 is balanced). Above
    # this limit the notebook uses the IQR fence, built from the middle half of the
    # values. Below it, it uses the 3-SD fence: three standard deviations either side of
    # the mean. A standard deviation is the typical distance from the average. Keep 0.5
    # unless you have a reason.
    "SKEW_LIMIT": 0.5,
    # The survey weight column. Each weight says how many people one answer stands for.
    # Check which population the weights cover and who is missing from the analysis.
    # Set to None if your survey has no weights.
    "WEIGHT": "_LLCPWT",
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from dskit.data import load_table
from dskit.eda.summaries import describe_numeric
from dskit.wrangle.cleaning import (
    choose_outlier_rule,
    codebook_report,
    compare_outlier_rules,
    outlier_bounds,
    recode_with_codebook,
)

raw = load_table(CONFIG["DATA"])
print(f"{len(raw):,} rows")
codebook_report(raw, CONFIG["CODEBOOK"])

# %% [markdown]
# ## Recode
#
# Rows with a missing, refused, or unexpected answer in any codebook column are
# dropped.

# %%
df = recode_with_codebook(raw, CONFIG["CODEBOOK"])
print(f"complete rows: {len(df):,} of {len(raw):,}")
df.head()

# %% [markdown]
# ## Outliers

# %%
rows_before = len(df)
for column, rule in CONFIG["OUTLIERS"].items():
    if rule is None:
        continue
    if rule == "auto":
        print(column)
        print(compare_outlier_rules(df[column]).round(3), end="\n\n")
        method = choose_outlier_rule(df[column], skew_limit=CONFIG["SKEW_LIMIT"])
        low, high = outlier_bounds(df[column], method)
        print(f"{column}: {method} fence {low:.3g} to {high:.3g}")
    else:
        low, high = rule
        print(f"{column}: fixed range {low} to {high}")
    df = df[df[column].between(low, high)]

print(f"rows removed as outliers: {rows_before - len(df):,} ({1 - len(df) / rows_before:.1%})")

# %% [markdown]
# ## Summaries

# %%
numeric_columns = df.select_dtypes("number").columns.tolist()
category_columns = [column for column in df.columns if column not in numeric_columns]
# A codebook of labeled answers only has no number columns to summarize or plot.
if numeric_columns:
    numeric_summary = describe_numeric(df[numeric_columns])
else:
    numeric_summary = "no number columns: see the shares of each answer below"
numeric_summary

# %%
if numeric_columns:
    n_plots = len(numeric_columns)
    fig, axes = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4), squeeze=False)
    for ax, column in zip(axes[0], numeric_columns, strict=True):
        sns.histplot(df[column], bins=40, ax=ax)
        ax.set_title(column, fontsize=13, fontweight="bold")
    plt.tight_layout()
    plt.show()

# %%
for column in category_columns:
    shares = df[column].value_counts(normalize=True).sort_index().rename("share")
    print(shares.round(3).to_frame(), end="\n\n")

# %% [markdown]
# ## Weighted versus unweighted
#
# Unweighted numbers describe the respondents kept in the table.
# [Weighted estimates](../../docs/glossary.md#statistics) count each answer by how many
# people it stands for. Both columns use the same rows with usable weights.
# The weights may miss differences between retained and excluded respondents.
# For population claims, check the survey's coverage and reasons for missing answers.
# Use a method that accounts for how the survey sampled people when estimating uncertainty.

# %%
if CONFIG["WEIGHT"]:
    weights = raw.loc[df.index, CONFIG["WEIGHT"]]
    # One missing weight would turn every weighted number into a missing value.
    has_weight = weights.notna()
    if not has_weight.all():
        print(f"rows left out of this table because their weight is missing: "
              f"{(~has_weight).sum():,} of {len(df):,}")  # fmt: skip
    weights, weighted_rows = weights[has_weight], df[has_weight]
    estimates = {}
    for column in numeric_columns:
        estimates[f"mean {column}"] = (
            weighted_rows[column].mean(),
            np.average(weighted_rows[column], weights=weights),
        )

    # For a category column, compare the share giving its most common answer.
    for column in category_columns:
        top_answer = weighted_rows[column].value_counts().index[0]
        is_top = (weighted_rows[column] == top_answer).astype(float)
        estimates[f"share {column} = {top_answer}"] = (
            is_top.mean(),
            np.average(is_top, weights=weights),
        )
    display_table = pd.DataFrame(estimates, index=["unweighted", "weighted"]).T
else:
    display_table = pd.DataFrame()
display_table
