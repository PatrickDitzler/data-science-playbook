# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Recipes: text columns and regular expressions
#
# How do you clean a column of typed-in text and pull facts out of it? The same thing
# spelled three ways counts as three different things, so counts and groups come out
# wrong. These short recipes tidy the text first, then extract what you need.
#
# They use pandas' `.str` methods, which work on a whole column at once. Some use
# regular expressions (regex), a short code for describing text patterns.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top): your data, the text column, and your spelling fixes. The demo uses the car
# names in the `mpg` data, such as "chevrolet chevelle malibu" and "vw rabbit custom".
# Each name starts with a maker, and some have misspellings or a variant in parentheses.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "mpg",
    # The free-text column to clean.
    "TEXT": "name",
    # A number column. Recipe 7 uses it to show how to read numbers stored as text.
    "NUMBER": "weight",
    # Spelling fixes for the first word, as wrong: right. Write both in lower case.
    # Find candidates in the "Most common first words" chart, then add them here.
    "FIXES": {
        "chevy": "chevrolet",
        "chevroelt": "chevrolet",
        "vw": "volkswagen",
        "vokswagen": "volkswagen",
        "toyouta": "toyota",
        "maxda": "mazda",
        "mercedes-benz": "mercedes",
    },
    # A regex. Rows whose text matches it are flagged in recipe 4. Put the words you
    # want to find between the parentheses, separated by |, which means "or".
    "KEYWORD_PATTERN": r"\b(?:diesel|wagon|sw)\b",
}

# %%
import matplotlib.pyplot as plt
import pandas as pd

from dskit.data import load_table

df = load_table(CONFIG["DATA"])
text_column = CONFIG["TEXT"]
print(df.shape)
df[text_column].head(10)

# %% [markdown]
# ## 1. Normalize: case, surrounding spaces, repeated spaces

# %%
df[text_column] = df[text_column].str.lower().str.strip().str.replace(r"\s+", " ", regex=True)
print("distinct values:", df[text_column].nunique())

# %% [markdown]
# ## 2. Split a column into parts
#
# `n=1` splits only at the first space. You get the first word and the rest.

# %%
parts = df[text_column].str.split(" ", n=1, expand=True)
df["first_word"] = parts[0]
df["rest"] = parts.get(1, pd.NA)  # there is no second part when no value has a space
df[[text_column, "first_word", "rest"]].head()

# %% [markdown]
# ## 3. Fix misspellings with a mapping
#
# `replace` with a dictionary changes only exact matches. Other values stay the same.

# %%
n_before = df["first_word"].nunique()
df["first_word"] = df["first_word"].replace(CONFIG["FIXES"])
print(f"distinct first words: {n_before} -> {df['first_word'].nunique()}")

# %%
top_words = df["first_word"].value_counts().head(15)
fig, ax = plt.subplots(figsize=(8, 5))
top_words.sort_values().plot.barh(ax=ax)
ax.set_title("Most common first words", fontsize=14, fontweight="bold")
ax.set_xlabel("Rows")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## 4. Flag rows with a pattern
#
# `\b` marks a word boundary, so `sw` matches the word "sw" but not "swift".

# %%
df["has_keyword"] = df[text_column].str.contains(CONFIG["KEYWORD_PATTERN"], regex=True, na=False)
print("rows matching the pattern:", int(df["has_keyword"].sum()))
df.loc[df["has_keyword"], text_column].head()

# %% [markdown]
# ## 5. Extract with named groups
#
# A named group is a labeled part of a regex. Each one becomes a column. Here they
# pull out the text in parentheses, and the first number anywhere in the text.

# %%
extracted = df[text_column].str.extract(r"\((?P<in_brackets>[^)]+)\)")
numbers = df[text_column].str.extract(r"(?P<n>\d+(?:\.\d+)?)")
extracted["first_number"] = numbers["n"].astype(float)
print("rows with text in brackets:", int(extracted["in_brackets"].notna().sum()))
print("rows containing a number:  ", int(extracted["first_number"].notna().sum()))
extracted.dropna(how="all").head()

# %% [markdown]
# ## 6. Length and word counts

# %%
df["n_chars"] = df[text_column].str.len()
df["n_words"] = df[text_column].str.count(r"\S+")
df[["n_chars", "n_words"]].describe().round(2)

# %% [markdown]
# ## 7. Parse numbers stored as formatted text
#
# Exports often store numbers as text, like `"$1,234.50"` or `"3,504 lbs"`. The fix
# removes everything that is not a digit, a point, or a minus sign. The demo turns a
# number column into text first. Then it reads it back and checks nothing changed.
# It does not handle a negative written in parentheses, such as `"($100)"`, which it
# would read as 100.

# %%
as_text = df[CONFIG["NUMBER"]].map(lambda value: f"${value:,.2f}" if pd.notna(value) else None)
parsed = pd.to_numeric(as_text.str.replace(r"[^\d.\-]", "", regex=True))
print(as_text.head(3).tolist())

# The text keeps two decimals and has no value for a gap, so compare the rows that have
# a number with that number rounded to two decimals.
known = df[CONFIG["NUMBER"]].notna()
round_trip_gap = (parsed[known] - df.loc[known, CONFIG["NUMBER"]].round(2)).abs()
print("round trip exact:", bool((round_trip_gap < 1e-9).all()))

# %% [markdown]
# ## 8. Store repeated strings as a category
#
# A column with few distinct values takes much less memory when stored as a category.

# %%
as_string = df["first_word"].astype("string")
as_category = df["first_word"].astype("category")
pd.Series(
    {
        "string (bytes)": as_string.memory_usage(deep=True),
        "category (bytes)": as_category.memory_usage(deep=True),
    }
)
