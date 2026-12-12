# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Autoencoder anomalies template
#
# Which rows in a table break the pattern most rows follow? An
# [autoencoder](../../docs/glossary.md#patterns-time-and-text) is a
# [neural network](../../docs/glossary.md#patterns-time-and-text) that squeezes each row
# through a narrow middle layer and then rebuilds it. It can keep only what most rows
# share, so a row that breaks the pattern comes back with a large
# [rebuild error](../../docs/glossary.md#patterns-time-and-text). Those rows are flagged.
# No labels are needed. This [template](../../docs/glossary.md#data-and-set-up) is a
# notebook you copy and point at your own data.
#
# A network is not always the best tool for this. So the notebook scores the same rows
# two simpler ways, as [baselines](../../docs/glossary.md#splitting-and-validation):
# * [PCA](../../docs/glossary.md#patterns-time-and-text) rebuild error, the straight-line
#   version of the same idea;
# * an [isolation forest](../../docs/glossary.md#patterns-time-and-text), which scores
#   how easily random splits cut a row off from the rest (template
#   `12-anomaly-detection/anomaly_detection`).
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. The demo uses forest plots in Colorado:
# mostly lodgepole pine, with about 1 in 100 cottonwood or willow plots mixed in. No
# method sees the tree type. The notebook uses it only at the end, as a small labeled
# set, to count who finds more.
#
# The steps:
# 1. Put every number column on one scale.
# 2. Train the autoencoder to rebuild the rows, and watch its
#    [loss](../../docs/glossary.md#fitting).
# 3. Score every row three ways: autoencoder, PCA, and isolation forest.
# 4. See how far the three methods agree on which rows to flag.
# 5. If you know some real anomalies, count how many each method finds.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/12-anomaly-detection/autoencoder-anomalies/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("deep")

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
    # Set both to None when you have no labels. They are never used to train or flag.
    "CHECK_COLUMN": "cover_type",
    "CHECK_VALUE": 4,
    # The share of rows to flag. Set it from how many rows you can check by hand.
    "FLAG_SHARE": 0.01,
    # The autoencoder: hidden layer sizes on the way in (mirrored on the way out), and
    # the width of the narrow middle layer. A narrower middle keeps less of each row.
    "HIDDEN": [32],
    "BOTTLENECK": 8,
    # PCA keeps enough directions to hold this share of the spread. 0.9 is 90%.
    "PCA_VARIANCE": 0.9,
    # The most passes over the rows (epochs). Early stopping can end sooner.
    "EPOCHS": 100,
    # How many rows the network sees before each update.
    "BATCH_SIZE": 128,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
    # "auto" uses a GPU if TensorFlow can (not on native Windows), else the CPU.
    # "cpu" or "gpu" forces one. The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
}

# %%
from dskit import device

DEVICE = device.pick(CONFIG["DEVICE"], "keras")  # before TensorFlow loads

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from dskit import settings
from dskit.anomaly import (
    anomaly_inputs,
    check_methods,
    fit_pca,
    flag_top,
    forest_scores,
    rebuild_error,
)
from dskit.data import load_table
from dskit.deep.autoencoder import build_autoencoder
from dskit.deep.training import early_stopping, epochs_run, plot_history, set_seed

set_seed(settings.SEED)
pd.set_option("display.precision", 3)
df = load_table(CONFIG["DATA"])
if CONFIG["ROWS"]:
    df = df.query(CONFIG["ROWS"])
# Put the rows in random order, cut to MAX_ROWS. The validation rows are the last 10%,
# so in a table sorted by date or type they would otherwise be unlike the rest.
n_rows = min(len(df), CONFIG["MAX_ROWS"] or len(df))
df = df.sample(n=n_rows, random_state=settings.SEED).reset_index(drop=True)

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
X = StandardScaler().fit_transform(features).astype("float32")
print(f"{len(df):,} rows, {X.shape[1]} number columns, each put on one scale")
if labels is not None:
    print(f"known anomalies (for checking only): {labels.sum():,} ({labels.mean():.2%})")

# %% [markdown]
# ## Train the autoencoder
#
# The network learns to output its own input. The rows are both what it reads and what
# it must rebuild. 10% of the rows are held back as
# [validation](../../docs/glossary.md#splitting-and-validation) rows. When their rebuild
# error stops falling, [early stopping](../../docs/glossary.md#fitting) ends training and
# keeps the best weights. The two loss lines should fall and then flatten together.

# %%
model = build_autoencoder(X.shape[1], CONFIG["HIDDEN"], CONFIG["BOTTLENECK"])
history = model.fit(
    X, X, validation_split=0.1, epochs=settings.pick(2, CONFIG["EPOCHS"]),
    batch_size=CONFIG["BATCH_SIZE"], callbacks=[early_stopping(patience=5)], verbose=0,
)  # fmt: skip
print(f"trained {epochs_run(history)} epochs")
plot_history(history, "loss", title="Autoencoder rebuild error while training")
plt.show()

# %% [markdown]
# ## Score every row three ways
#
# Each score is "higher means more unusual". The two rebuild errors are the average
# squared gap between a row and its rebuilt copy.

# %%
pca = fit_pca(X, CONFIG["PCA_VARIANCE"])
pca_rebuilt = pca.inverse_transform(pca.transform(X))
scores = {
    "autoencoder": rebuild_error(X, model.predict(X, verbose=0)),
    f"PCA ({pca.n_components_} directions)": rebuild_error(X, pca_rebuilt),
    "isolation forest": forest_scores(X),
}
print(f"autoencoder middle layer: {CONFIG['BOTTLENECK']} numbers per row")
print(f"PCA keeps {pca.n_components_} directions for {CONFIG['PCA_VARIANCE']:.0%} of the spread")

fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, (method, row_scores) in zip(axes, scores.items(), strict=True):
    _, cutoff = flag_top(row_scores, CONFIG["FLAG_SHARE"])
    ax.hist(row_scores, bins=60, color="tab:blue")
    ax.axvline(cutoff, color="tab:red", linestyle="--")
    ax.set_title(method)
    ax.set_xlabel("score (dashed: flag cutoff)")
axes[0].set_ylabel("Rows")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Do the methods agree?
#
# Each method flags its top share of rows. The table counts the rows each pair of
# methods both flag. Rows that every method flags are the safest to check first. Low
# overlap means the methods see different kinds of "unusual", not that one is wrong.

# %%
flags = {
    method: flag_top(row_scores, CONFIG["FLAG_SHARE"])[0] for method, row_scores in scores.items()
}

both_flagged = {}
for method, flagged in flags.items():
    both_flagged[method] = {
        other: int((flagged & other_flagged).sum()) for other, other_flagged in flags.items()
    }
overlap = pd.DataFrame(both_flagged)

all_three = np.logical_and.reduce(list(flags.values()))
print(f"rows flagged by all three: {all_three.sum():,}")
overlap

# %% [markdown]
# ## Who finds more?
#
# With a small labeled set, count the known anomalies among each method's highest
# scores. "Found in top k" uses k equal to the number of known anomalies, so a perfect
# method finds all k. [Average precision](../../docs/glossary.md#scores-for-predicting-categories)
# sums up the whole ranking: 1 is perfect, and random order gets the share of anomalies.
# One run on one sample is one test, so treat close scores as a tie. Without labels,
# skip this cell and check the flagged rows by hand.

# %%
if labels is None:
    print("no labels: check the flagged rows by hand instead")
    found = None
elif labels.sum() == 0:
    print(
        "No known anomaly is in these rows, so there is nothing to count. Raise MAX_ROWS, "
        "or check CHECK_COLUMN and CHECK_VALUE."
    )
    found = None
else:
    found = check_methods(labels, scores)
found
