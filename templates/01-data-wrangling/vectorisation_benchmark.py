# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Recipes: loops versus vectorized code, timed
#
# Does it matter how you write code that goes through a table? On a few hundred rows it
# hardly does. On millions of rows, the slow way can take minutes where the fast way
# takes a moment.
#
# Here one task is done six ways: give every row a label from a number column, using
# fixed cut-points. The notebook checks all six give the same labels, then times them.
# "Vectorized" code works on a whole column at once instead of one row at a time.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top): your data, the number column, and its bands. The demo labels diamond
# prices.
#
# Timings depend on your computer and change from run to run. Look at the ranking, not
# the exact times.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    # Change this first.
    "DATA": "diamonds",
    # The number column to label.
    "COLUMN": "price",
    # The cut-points. Each band includes its upper edge, so 0 to 1000 (with 1000) is
    # "budget".
    # Set them to the bands that make sense for your column.
    "BINS": [0, 1000, 5000, 10000, float("inf")],
    # A name for each band. You need one fewer label than cut-points.
    "LABELS": ["budget", "mid-range", "premium", "luxury"],
    # How many times to time each method. The fastest run counts, because slower runs
    # are usually the computer doing something else. Raise it for steadier timings.
    "REPEATS": 3,
}

# %%
import time
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import settings
from dskit.data import load_table

df = load_table(CONFIG["DATA"])
df = df.dropna(subset=[CONFIG["COLUMN"]]).reset_index(drop=True)
column = CONFIG["COLUMN"]
bins = CONFIG["BINS"]
labels = CONFIG["LABELS"]
print(f"{len(df):,} rows")


def label_one(value):
    """The rule written for a single value."""
    if value <= bins[0]:
        return None
    for upper, label in zip(bins[1:], labels, strict=True):
        if value <= upper:
            return label
    return None


# %% [markdown]
# ## The six versions


# %%
def with_loop(frame):
    band_labels = []
    for value in frame[column]:
        band_labels.append(label_one(value))
    return pd.Series(band_labels, index=frame.index)


def with_iterrows(frame):
    # iterrows builds a new pandas Series for every row. That is why it is so slow.
    return pd.Series([label_one(row[column]) for _, row in frame.iterrows()], index=frame.index)


def with_itertuples(frame):
    position = frame.columns.get_loc(column) + 1  # Position 0 holds the row index.
    return pd.Series([label_one(row[position]) for row in frame.itertuples()], index=frame.index)


def with_apply(frame):
    return frame[column].apply(label_one)


def with_np_select(frame):
    values = frame[column].to_numpy()
    conditions = [(values > low) & (values <= high) for low, high in pairwise(bins)]
    return pd.Series(np.select(conditions, labels, default=None), index=frame.index)


def with_pd_cut(frame):
    return pd.cut(frame[column], bins=bins, labels=labels).astype(object)


methods = {
    "Python loop": with_loop,
    "iterrows": with_iterrows,
    "itertuples": with_itertuples,
    "Series.apply": with_apply,
    "np.select": with_np_select,
    "pd.cut": with_pd_cut,
}

# %% [markdown]
# ## Check they agree, then time them

# %%
reference = with_pd_cut(df)
for name, method in methods.items():
    # Compare as text, because the versions return slightly different text types.
    same = method(df).astype("string").equals(reference.astype("string"))
    assert same, f"{name} gives different labels"
print("all six versions give identical labels")

repeats = settings.pick(1, CONFIG["REPEATS"])
timings = {}
for name, method in methods.items():
    runs = []
    for _ in range(repeats):
        start = time.perf_counter()
        method(df)
        runs.append(time.perf_counter() - start)
    timings[name] = min(runs)

timing_table = pd.Series(timings, name="seconds").sort_values().to_frame()
timing_table["times slower than fastest"] = (
    timing_table["seconds"] / timing_table["seconds"].min()
).round(1)
timing_table["rows per second"] = (len(df) / timing_table["seconds"]).round(-3)
timing_table

# %%
fig, ax = plt.subplots(figsize=(8, 4.5))
timing_table["seconds"].sort_values().plot.barh(ax=ax, logx=True)
ax.set_xlabel("Seconds (log scale, fastest of the repeats)")
ax.set_title(f"Labelling {len(df):,} rows six ways", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The result

# %%
reference.value_counts().reindex(labels).to_frame("rows")
