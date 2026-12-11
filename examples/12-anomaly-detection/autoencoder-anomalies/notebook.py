# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Finding rare forest plots with an autoencoder, and two simpler methods
#
# This notebook asks whether a neural network finds unusual rows in a table better than
# two simple methods. Nothing here uses labels to learn. The only labels are kept aside to
# count who finds more.
#
# An autoencoder is a neural network that squeezes each row through a narrow middle layer
# (the bottleneck) and then rebuilds it. It can keep only the patterns most rows share. So
# a row that breaks them comes back with a large rebuild error, the average squared gap
# between the row and its rebuilt copy.
#
# The two simpler methods are the baselines:
# * PCA (principal component analysis) rebuild error: the same idea with straight lines
#   instead of a network;
# * an isolation forest: it splits the rows at random, again and again, and scores how
#   quickly a row ends up alone.
#
# **Data:** the Covertype table from the UCI Machine Learning Repository (Blackard, 1998;
# CC BY 4.0). Each row is a 30 by 30 meter plot of forest in Colorado, with its
# elevation, slope, distances to water, roads, and past fires, its shade at three times of
# day, and 0/1 flags for its wilderness area and soil type. The notebook keeps plots of
# lodgepole pine (type 2), the most common tree, and cottonwood or willow (type 4), the
# rarest. Cottonwood and willow are about 1 plot in 100, so they play the anomalies. FAST
# mode uses a small set of stand-in data with the same columns instead.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("deep")

# %%
from dskit import device

DEVICE = device.pick("auto", "keras")  # before TensorFlow loads; DSKIT_DEVICE overrides "auto"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler, StandardScaler

from dskit import settings
from dskit.anomaly import check_methods, fit_pca, flag_top, forest_scores, rebuild_error
from dskit.data import load_dataset
from dskit.deep.autoencoder import build_autoencoder
from dskit.deep.training import early_stopping, epochs_run, plot_history, set_seed

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load the plots

# %%
plots = load_dataset("covertype")
plots = plots[plots["cover_type"].isin([2, 4])].reset_index(drop=True)
print(f"{len(plots):,} plots of lodgepole pine or cottonwood/willow")
print(f"share that are cottonwood/willow: {(plots['cover_type'] == 4).mean():.2%}")
plots.groupby("cover_type")[["elevation", "slope", "horizontal_distance_to_hydrology"]].median()

# %% [markdown]
# Cottonwood and willow plots sit lower than the pines. That alone could give them away,
# so a method that only spots low plots would do well here. Keep that in mind when you
# read the scores.
#
# Each run draws 20,000 plots at random (FAST mode: fewer), so a run takes seconds. A
# new sample per seed shows how much the scores move between samples. A seed is the
# starting number for the random choices.


# %%
def sample_plots(seed: int):
    """A random sample of plots, every column on one scale, and the check labels."""
    n_plots = min(settings.pick(1_000, 20_000), len(plots))
    sample = plots.sample(n=n_plots, random_state=seed).reset_index(drop=True)
    labels = (sample["cover_type"] == 4).astype(int).to_numpy()
    features = sample.drop(columns="cover_type")
    return features, StandardScaler().fit_transform(features).astype("float32"), labels


def score_three_ways(X, seed: int, bottleneck: int = 8):
    """The autoencoder, PCA, and isolation forest scores for every row, higher is odder."""
    set_seed(seed)
    model = build_autoencoder(X.shape[1], hidden=[32], bottleneck=bottleneck)
    history = model.fit(
        X, X, validation_split=0.1, epochs=settings.pick(2, 100), batch_size=128,
        callbacks=[early_stopping(patience=5)], verbose=0,
    )  # fmt: skip
    pca = fit_pca(X, variance=0.9, random_state=seed)
    scores = {
        "autoencoder": rebuild_error(X, model.predict(X, verbose=0)),
        "PCA": rebuild_error(X, pca.inverse_transform(pca.transform(X))),
        "isolation forest": forest_scores(X, random_state=seed),
    }
    return scores, history, pca.n_components_


# %% [markdown]
# ## One run, in detail
#
# The autoencoder has 54 inputs, a layer of 32, a middle layer of 8, a layer of 32, and
# 54 outputs. It learns to output its own input. 10% of the rows are held back as
# validation rows, and early stopping ends training when their rebuild error stops
# falling.

# %%
features, X, labels = sample_plots(seed=0)
scores, history, n_directions = score_three_ways(X, seed=0)
print(f"{len(X):,} plots, {labels.sum()} cottonwood/willow; "
      f"autoencoder trained {epochs_run(history)} epochs; "
      f"PCA keeps {n_directions} directions")  # fmt: skip
plot_history(history, "loss", title="Autoencoder rebuild error while training")
plt.show()

# %% [markdown]
# Who finds more? "Found in top k" counts the known anomalies among each method's k
# highest scores, where k is the number of known anomalies. A perfect method finds all k.
# Average precision sums up the whole ranking: 1 is perfect, and random order gets the
# share of anomalies.

# %%
check_methods(labels, scores)

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 3.6))
for ax, (name, method_scores) in zip(axes, scores.items(), strict=True):
    bins = np.linspace(method_scores.min(), np.quantile(method_scores, 0.999), 60)
    ax.hist(method_scores[labels == 0], bins=bins, color="tab:blue", alpha=0.7, density=True,
            label="pine")  # fmt: skip
    ax.hist(method_scores[labels == 1], bins=bins, color="tab:red", alpha=0.7, density=True,
            label="cottonwood/willow")  # fmt: skip
    ax.set_title(name)
    ax.set_xlabel("score (higher is more unusual; top 0.1% not shown)")
axes[0].set_ylabel("Share of plots (each color sums to 1)")
axes[0].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Do the methods find the same plots?
#
# Each method flags its top 1% of plots, the number someone might check by hand. The
# table counts the flagged plots that are cottonwood or willow, and how many of those
# each pair of methods both caught.

# %%
flags = {name: flag_top(method_scores, 0.01)[0] for name, method_scores in scores.items()}
caught = {name: flagged & (labels == 1) for name, flagged in flags.items()}

# For each pair of methods, the rare plots both of them caught
caught_by_both = {}
for column_method, column_caught in caught.items():
    caught_by_both[column_method] = {
        row_method: int((column_caught & row_caught).sum())
        for row_method, row_caught in caught.items()
    }
pd.DataFrame(caught_by_both)

# %% [markdown]
# What does each method catch? Compare the median caught plot with the median pine plot,
# on a few telling columns.

# %%
columns = ["elevation", "horizontal_distance_to_hydrology", "hillshade_3pm",
           "wilderness_area_3", "soil_type_2", "soil_type_9"]  # fmt: skip
profile = {"all pine plots": features.loc[labels == 0, columns].median()}
for name, caught_rows in caught.items():
    profile[f"caught by {name}"] = features.loc[caught_rows, columns].median()
pd.DataFrame(profile).T

# %% [markdown]
# ## Does the ranking hold on other samples?
#
# One sample is one test. So repeat the whole run, sample and training, for three seeds.
# The autoencoder also runs with a middle layer of 4 and of 16, to see if the width
# matters.

# %%
rows = []
for seed in settings.pick([0], [0, 1, 2]):
    _, X_seed, labels_seed = sample_plots(seed)
    for bottleneck in [4, 8, 16]:
        seed_scores, _, _ = score_three_ways(X_seed, seed, bottleneck)
        # The other methods do not depend on the width, so keep them from the 8-wide run only
        if bottleneck != 8:
            seed_scores = {f"autoencoder ({bottleneck} wide)": seed_scores["autoencoder"]}

        method_table = check_methods(labels_seed, seed_scores).drop(index="random order")
        method_table.columns = ["found in top k", "average precision"]
        for method, row in method_table.iterrows():
            rows.append({"seed": seed, "k": int(labels_seed.sum()), "method": method, **row})

runs = pd.DataFrame(rows)
runs["share found"] = runs["found in top k"] / runs["k"]
print(runs.pivot(index="method", columns="seed", values="found in top k").to_string())
runs.groupby("method")[["share found", "average precision"]].agg(["mean", "min", "max"])

# %% [markdown]
# ## Do the two simple scores depend on set-up choices?
#
# Two choices above were never tested. First, every column was z-scored (put on one
# scale, where 0 is the column's average), including the 44 flags that are 0 or 1. A
# flag that is on in very few plots then turns into a very large number, so PCA can call
# a plot unusual only for its rare soil type. The other 10 columns are measures, such as
# elevation and slope. Second, each tree of the forest draws 256 plots, the scikit-learn
# default.
#
# The cell below changes one choice at a time, for PCA and the forest only, on the same
# three samples. It is a sensitivity check: it shows how far the counts move when a
# choice changes. It does not pick a new set-up. Choosing the set-up that finds the most
# labeled plots would use the labels to build the method, which nothing else here does.
# The autoencoder is not rerun, so its counts under the other scalings are unknown.
#
# The table counts the rare plots found in the top k, where k is the number of rare
# plots in each sample. The interquartile range is the spread of the middle half of a
# column's values.

# %%
sensitivity = {}
for seed in settings.pick([0], [0, 1, 2]):
    features_seed, X_seed, labels_seed = sample_plots(seed)
    is_flag = features_seed.isin([0, 1]).all()
    measures = features_seed.loc[:, ~is_flag]
    flag_values = features_seed.loc[:, is_flag].to_numpy()
    tables = {
        "PCA, every column z-scored (as above)": X_seed,
        "PCA, flags left as 0/1, measures z-scored": np.hstack(
            [StandardScaler().fit_transform(measures), flag_values]
        ).astype("float32"),
        "PCA, flags left as 0/1, measures scaled by median and interquartile range": np.hstack(
            [RobustScaler().fit_transform(measures), flag_values]
        ).astype("float32"),
    }
    seed_scores = {}
    for name, table in tables.items():
        pca = fit_pca(table, variance=0.9, random_state=seed)
        seed_scores[name] = rebuild_error(table, pca.inverse_transform(pca.transform(table)))
    # A tree cannot draw more plots than the sample holds (FAST mode has fewer).
    for per_tree in [256, min(1024, len(X_seed))]:
        forest = IsolationForest(n_estimators=200, max_samples=per_tree, random_state=seed)
        name = f"forest, {per_tree} plots per tree" + (" (as above)" if per_tree == 256 else "")
        seed_scores[name] = -forest.fit(X_seed).score_samples(X_seed)

    found = check_methods(labels_seed, seed_scores).drop(index="random order").iloc[:, 0]
    sensitivity[f"seed {seed}"] = found.astype(int)
    print(
        f"seed {seed}: {int(is_flag.sum())} flag columns, {int(labels_seed.sum())} rare plots (k)"
    )

pd.DataFrame(sensitivity).rename_axis("set-up")

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **With every column z-scored, the isolation forest finds the most rare plots.** Over
#   three samples of 20,000 plots, it finds 39.8% of the cottonwood and willow plots
#   among its top k on average, where k is their number. The autoencoder finds 28.2% and
#   PCA 11.7%, and random order would find about 1%. That ranking belongs to this set-up
#   only, as the sensitivity check shows.
# * **Under that set-up, the order holds in every sample.** The forest finds the most
#   and PCA the fewest in each of the three samples. Average precision tells the same
#   story: 0.377 for the forest, 0.207 for the autoencoder, and 0.075 for PCA.
# * **The ranking depends on how the 0/1 flags are scaled.** With every column z-scored,
#   PCA finds 6, 37, and 29 rare plots in the three samples. With the flags left as 0/1
#   and the measures scaled by median and interquartile range, it finds 101, 130, and
#   134, more than the forest's 58, 72, and 112. The check uses the labels, so it shows
#   the ranking is fragile, not which scaling is right.
# * **Leaving the flags as 0/1 is not enough on its own.** With the measures still
#   z-scored, PCA finds only 7, 14, and 10. So no single scaling choice explains the
#   jump, and the autoencoder was not rerun under any of them.
# * **Much of the forest's swing between samples is its own randomness.** With 256 plots
#   per tree it finds 58, 72, and 112 rare plots, where k is 178, 198, and 222. With
#   1,024 plots per tree it finds 107, 108, and 107.
# * **With every column z-scored, the network beats straight lines at the same idea.**
#   Both rebuild each row, and the autoencoder finds more than PCA in every sample. PCA
#   keeps 38 directions in the first sample, against the network's middle layer of 8.
#   This does not hold in general: PCA finds far more under another scaling, where the
#   network was not run.
# * **No width of the middle layer wins every time.** A middle layer of 8 finds the most
#   on average (28.2%), against 22.7% for 4 and 19.3% for 16. But 4 wins in the second
#   sample, and 16 finds only 13 of 178 in the first. The width matters less than the
#   luck of the sample.
# * **The methods catch different plots.** In the first sample, each method flags its
#   top 1%. The forest's flags hold 62 cottonwood or willow plots and the autoencoder's
#   49, but only 8 plots are in both. Checking the flags of both finds more than either
#   alone.
# * **Each method sees a different kind of "unusual".** The rare plots the forest catches
#   sit on soil type 2 and get little sun at 3 pm (a median shade score of 62, against 142
#   for pine). The ones the autoencoder catches sit right next to water (a median distance
#   of 0 meters, against 240). All of them lie low: the rare plots' median elevation is
#   2231 meters, against 2935 for pine.
# * **Most rare plots look ordinary to every method.** Even the forest's top 1% holds only
#   62 of the 178 rare plots in the first sample. An unusual row is not always the kind you
#   are looking for, and a row you want is not always unusual.
#
# ## Reuse
#
# * Pattern: score rows with more than one method, flag the top share you can check by
#   hand, and count hits on a small labeled set before you trust any one method. The
#   templates `12-anomaly-detection/autoencoder_anomalies` and `12-anomaly-detection/anomaly_detection`
#   follow it.
# * Functions: `dskit.anomaly.forest_scores`, `fit_pca`, `rebuild_error`, `flag_top`,
#   `check_methods`, `unusual_columns`; `dskit.deep.autoencoder.build_autoencoder`.
