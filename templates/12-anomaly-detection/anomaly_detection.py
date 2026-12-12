# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Anomaly detection template
#
# Which rows in a table look unlike the rest? Finding them is
# [anomaly detection](../../docs/glossary.md#patterns-time-and-text). You need no labels:
# the method learns what typical rows look like and scores how far each row is from it.
# Use it to find errors in data entry, odd transactions to review, or rare cases worth a
# closer look. Unusual is not the same as wrong: a flag tells you where to look, and a
# person decides what it is. This [template](../../docs/glossary.md#data-and-set-up) is a notebook you
# copy and point at your own data.
#
# The method is an [isolation forest](../../docs/glossary.md#patterns-time-and-text). It
# splits the rows at random, again and again. An unusual row ends up alone after only a
# few splits, so it gets a high score.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. The demo uses forest plots in Colorado:
# mostly lodgepole pine, with about 1 in 100 cottonwood or willow plots mixed in. The
# model never sees the tree type. The notebook uses it only at the end, to check how
# many rare plots the flags caught.
#
# The steps:
# 1. Put every number column on one scale. The forest does not need it, but the same
#    table then also suits methods that do.
# 2. Score each row with the isolation forest.
# 3. Choose how many rows to flag. Base it on how many you can check by hand.
# 4. Check the flags by hand: for each flagged row, the columns that make it unusual.
# 5. If you know some real anomalies, count how many the flags caught.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/12-anomaly-detection/autoencoder-anomalies/`. It compares this method
# with PCA and an autoencoder on the same data.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "covertype",
    # Keep only rows that match this pandas query. None keeps every row. The demo keeps
    # lodgepole pine (type 2) and cottonwood or willow (type 4), which is 1% of the rows.
    "ROWS": "cover_type in [2, 4]",
    # Columns to leave out: identifiers, dates, and any label. Every other number column
    # is used. CHECK_COLUMN is always excluded.
    "IGNORE": ["cover_type"],
    # Optional, only to check the flags: the column and value that mark a known anomaly.
    # Set both to None when you have no labels. They are never used to choose the flags.
    "CHECK_COLUMN": "cover_type",
    "CHECK_VALUE": 4,
    # The share of rows to flag. Set it from how many rows you can check by hand.
    "FLAG_SHARE": 0.01,
    # How many random trees the forest grows. More trees give steadier scores.
    "N_TREES": 200,
    # How many flagged rows to show for checking by hand.
    "SHOW": 10,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dskit import settings
from dskit.anomaly import anomaly_inputs, flag_table, flag_top, forest_scores, unusual_columns
from dskit.data import load_table

pd.set_option("display.precision", 3)
df = load_table(CONFIG["DATA"])
if CONFIG["ROWS"]:
    df = df.query(CONFIG["ROWS"])
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)
df = df.reset_index(drop=True)

numbers, labels = anomaly_inputs(
    df, CONFIG["IGNORE"], CONFIG["CHECK_COLUMN"], CONFIG["CHECK_VALUE"]
)
# A column with a missing value cannot be scored, so it is left out. Check the names.
features = numbers.dropna(axis=1)
left_out = [column for column in numbers.columns if column not in features.columns]
if left_out:
    print(f"columns left out because they have missing values: {left_out}")
if features.shape[1] == 0:
    raise ValueError(
        "Every number column has a missing value, so no column is left to score. Fill "
        "the gaps in your data, or remove the rows that have them, then run this again."
    )
print(f"{len(df):,} rows, {features.shape[1]} number columns used")
if labels is not None:
    print(f"known anomalies (for checking only): {labels.sum():,} ({labels.mean():.2%})")

# %% [markdown]
# ## Score every row
#
# The forest scores every row. A higher score means more unusual. Each column is first
# put on one scale (a [z-score](../../docs/glossary.md#data-and-set-up)). That changes
# nothing for the forest: it splits one column at a time, so a column's units do not
# matter. The scaled table is kept so you can try a method that measures distance, such
# as PCA, on the same numbers.

# %%
X = StandardScaler().fit_transform(features)
scores = forest_scores(X, n_trees=CONFIG["N_TREES"], random_state=settings.SEED)
flags, cutoff = flag_top(scores, CONFIG["FLAG_SHARE"])

fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(scores, bins=60, color="tab:blue")
ax.axvline(
    cutoff, color="tab:red", linestyle="--", label=f"flag the top {CONFIG['FLAG_SHARE']:.1%}"
)
ax.set_xlabel("Anomaly score (higher is more unusual)")
ax.set_ylabel("Rows")
ax.set_title("Most rows score low; the flags are the long tail on the right")
ax.legend()
plt.show()
print(f"{flags.sum():,} rows flagged at a score of {cutoff:.3f} or more")

# %% [markdown]
# ## Choose how many rows to flag
#
# No score says where "unusual" starts. So choose the share from how many rows someone
# can check. The table shows how many rows each share flags. Flag more and you find
# more, with more false alarms. The labels stay out of this choice. A share picked
# because it scores well on the labels would make the check at the end look too good.

# %%
flag_table(scores, [0.005, 0.01, 0.02, 0.05])

# %% [markdown]
# ## Check the flags by hand
#
# A flag is a question, not an answer. For each flagged row, the table lists the three
# columns furthest from a typical row, with the typical value next to them. Read them:
# is it a data error, a rare but real case, or something to act on?

# %%
top_rows = np.argsort(-scores)[: CONFIG["SHOW"]]
hand_check = unusual_columns(features, top_rows, features)
hand_check.insert(0, "score", scores[top_rows])
if labels is not None:
    hand_check.insert(1, "known anomaly", labels[top_rows].astype(bool))
hand_check

# %% [markdown]
# ## How good are the flags?
#
# Compare the flags with random picking.
# [Precision](../../docs/glossary.md#scores-for-predicting-categories) is the share of
# flags that are real, and
# [recall](../../docs/glossary.md#scores-for-predicting-categories) is the share of real
# anomalies flagged. Picking rows at random finds anomalies at their overall rate, so
# precision well above that rate means the scores carry real signal. Without labels,
# skip this cell and rely on the hand checks above.

# %%
if labels is None:
    print("no labels: check the flagged rows by hand instead")
elif labels.sum() == 0:
    print(
        "No known anomaly is in these rows, so there is nothing to count. Raise MAX_ROWS, "
        "or check CHECK_COLUMN and CHECK_VALUE."
    )
else:
    n_found = labels[flags].sum()
    print(
        f"precision, flags that are known anomalies: {n_found} of {flags.sum()} "
        f"({n_found / flags.sum():.1%})"
    )
    print(f"random picking would expect: {labels.mean():.1%}")
    print(
        f"recall, known anomalies flagged: {n_found} of {labels.sum()} "
        f"({n_found / labels.sum():.1%})"
    )
