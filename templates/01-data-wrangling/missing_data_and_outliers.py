# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Recipes: missing data and outliers
#
# Where is your data missing, which values are extreme, and what should you do about
# them? Gaps and extreme values (outliers) can quietly shift an average or mislead a
# model. These short recipes find them and compare your options. Each recipe stands
# alone.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top): your data and the columns to check. The demo uses the Titanic passenger
# list. It has missing ages, a mostly empty deck column, and a few extremely high fares.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "titanic",
    # Number columns to fill in and check for outliers.
    "NUMERIC": ["age", "fare"],
    # Text or category columns with gaps.
    "CATEGORICAL": ["deck", "embark_town"],
    # A column whose groups differ, such as ticket class. Gaps are filled per group.
    # Pick the column most likely to explain the gaps in your data.
    "GROUP": "pclass",
    # Columns with a larger share missing than this (0.5 = half) are flagged to drop.
    # Lower it if you would rather lose a column than fill most of it with guesses.
    "DROP_THRESHOLD": 0.5,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd

from dskit.data import load_table
from dskit.eda.summaries import missing_table
from dskit.wrangle.cleaning import choose_outlier_rule, compare_outlier_rules, outlier_bounds

df = load_table(CONFIG["DATA"])
print(df.shape)

# %% [markdown]
# ## 1. Where are the gaps?

# %%
missing_table(df)

# %% [markdown]
# ## 2. Is missingness related to another column?
#
# If the share missing differs a lot between groups, the gaps are not random. Dropping
# those rows would then tilt the data toward some groups.

# %%
cols = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]
df[cols].isna().groupby(df[CONFIG["GROUP"]]).mean().round(3)

# %% [markdown]
# ## 3. Drop: rows missing a key column, columns missing too much

# %%
too_sparse = df.columns[df.isna().mean() > CONFIG["DROP_THRESHOLD"]].tolist()
print("columns missing more than the threshold:", too_sparse)
print("rows with every numeric column present:", len(df.dropna(subset=CONFIG["NUMERIC"])))
print("rows at least 90% complete:", len(df.dropna(thresh=int(0.9 * df.shape[1]))))

# %% [markdown]
# ## 4. Flag, then fill
#
# Add a yes/no column before you fill a gap. Then a model can still see which values
# were filled in (imputed). Numbers get the median (middle value) of their group.
# Categories get an `"Unknown"` value. Category-type columns need that value added to
# their list first.

# %%
filled = df.copy()
for col in CONFIG["NUMERIC"]:
    filled[f"{col}_was_missing"] = filled[col].isna()
    group_median = filled.groupby(CONFIG["GROUP"])[col].transform("median")
    filled[col] = filled[col].fillna(group_median).fillna(filled[col].median())

for col in CONFIG["CATEGORICAL"]:
    if isinstance(filled[col].dtype, pd.CategoricalDtype):
        filled[col] = filled[col].cat.add_categories("Unknown")
    filled[col] = filled[col].fillna("Unknown")

print("missing cells left in the handled columns:", int(filled[cols].isna().sum().sum()))
filled[[f"{c}_was_missing" for c in CONFIG["NUMERIC"]]].mean().rename("share imputed")

# %%
# Filling with each group's median keeps the gaps between groups. One overall median
# would erase them.
pd.DataFrame(
    {
        "overall median fill": df[CONFIG["NUMERIC"][0]]
        .fillna(df[CONFIG["NUMERIC"][0]].median())
        .groupby(df[CONFIG["GROUP"]])
        .mean(),
        "group median fill": filled.groupby(CONFIG["GROUP"])[CONFIG["NUMERIC"][0]].mean(),
    }
).round(2)

# %% [markdown]
# ## 5. Outlier fences: IQR or three standard deviations?
#
# A fence is the cut-off beyond which a value counts as an outlier. There are two
# common fences.
# - The 3-SD fence: three [standard deviations](../../docs/glossary.md#statistics) (SD,
#   the typical distance from the average) either side of the mean. It assumes the
#   values spread out evenly on both sides.
# - The IQR fence: built from the
#   [interquartile range](../../docs/glossary.md#statistics) (IQR), the span of the
#   middle half of the values. It copes better with lopsided data.
#
# Skew measures how lopsided the values are; 0 means balanced. `choose_outlier_rule`
# tries the 3-SD fence first. If the data are still lopsided (|skew| > 0.5), it uses the
# IQR fence instead.
#
# This is a rough rule of thumb, not a test. For a lopsided amount such as a fare, a
# log scale or a known valid range often beats either fence. Check who a fence flags
# before you drop anyone.

# %%
for col in CONFIG["NUMERIC"]:
    print(col, "->", choose_outlier_rule(filled[col]))
    print(compare_outlier_rules(filled[col]).round(3), end="\n\n")

# %% [markdown]
# ## 6. Three ways to treat outliers
#
# - Flag them: keep the row and add a yes/no column.
# - Clip them: pull each one back to the fence (this is called winsorizing).
# - Drop them: remove the rows.
#
# Clipping keeps every row. Dropping changes who is in the data.

# %%
col = CONFIG["NUMERIC"][-1]
low, high = outlier_bounds(filled[col], choose_outlier_rule(filled[col]))
treated = pd.DataFrame(
    {
        "original": filled[col],
        "clipped": filled[col].clip(low, high),
        "dropped": filled[col].where(filled[col].between(low, high)),
    }
)
print(
    f"{col}: fence {low:.3g} to {high:.3g}; flagged rows: {(~filled[col].between(low, high)).sum()}"
)
treated.describe().round(2)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharey=True)
for ax, name in zip(axes, treated.columns, strict=True):
    ax.hist(treated[name].dropna(), bins=40)
    ax.set_title(f"{col}: {name}", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()
