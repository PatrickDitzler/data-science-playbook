# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Explore one table before you change it
#
# Can you count one row per person, order, or day? Which columns have gaps?
# This [template](../../docs/glossary.md#data-and-set-up) counts what is present
# without showing individual records, filling gaps, or deleting rows.
# If you plan to predict an outcome, set aside the
# [test set](../../docs/glossary.md#splitting-and-validation) first.
# Give this notebook only the rows you can learn from.
#
# The offline practice question is whether the student table records absences
# for every row. Set DATA to your file to ask the same question about your columns.
# Use the [cleaning example](../../examples/01-data-wrangling/candy-survey-cleaning/)
# to see how to document changes once you understand the gaps.

# %%
CONFIG = {
    # None uses the included practice table. Otherwise give a CSV, Parquet, or Excel path.
    "DATA": None,
    # Columns that together should identify one row, such as ["order", "line"].
    # Leave empty if you do not know. Never assume a unique number identifies a person.
    "KEYS": [],
    # Optional number columns to summarize. Leave empty to share only counts.
    "MEASURES": [],
}

# %%
from dskit import settings
from dskit.data import load_table
from dskit.eda.summaries import column_profile, data_quality, key_counts, measure_summary

source = CONFIG["DATA"]
if source is None:
    source = settings.SAMPLE_DIR / "student_performance.csv"
df = load_table(source)
profile = column_profile(df)
quality = data_quality(df)
print(f"{quality['rows']:,} rows and {quality['columns']:,} columns")
print(f"Exact repeats after the first copy: {quality['duplicate rows']:,}")
print(f"Missing cells: {quality['missing cells']:,}")
profile

# %% [markdown]
# ## Check what one row represents
#
# Present plus missing should equal the row count in each column.
# A blank might mean "unknown" or "does not apply". A code like 999 can look
# like a real number. Check the source's definitions before deciding what to do.
#
# A [key](../../docs/glossary.md#data-and-set-up) is a column or combination
# of columns that identifies a record. Repeated keys could mean repeat visits.
# Ask the person who made the table before changing them.

# %%
if CONFIG["KEYS"]:
    print(key_counts(df, CONFIG["KEYS"]))
else:
    print("No key specified. Exact repeats alone cannot tell you how many people there are.")

# %% [markdown]
# ## Check a measurement
#
# Set MEASURES to ["absences"] for practice. Check the units and compare the
# smallest and largest values with what is possible. The median is the middle
# value after sorting. Each summary uses only the values present in that column.
# Even a summary can reveal a person in a small group. Check before sharing.

# %%
if CONFIG["MEASURES"]:
    from IPython.display import display

    display(measure_summary(df, CONFIG["MEASURES"]))
else:
    print("Choose a measurement in MEASURES to see its range and middle value.")

# %% [markdown]
# ## Record the answer in your project README
#
# Name the file version, what each row represents, and the columns you checked.
# Give the count with a value out of all rows. Note any gaps or repeated keys
# and what you still need to ask. Complete records can still leave people out.
# These checks alone cannot establish why two groups differ.
