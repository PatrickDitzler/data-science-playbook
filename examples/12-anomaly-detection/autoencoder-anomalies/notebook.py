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
from sklearn.preprocessing import StandardScaler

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
    ax.set_xlabel("score (higher is more unusual)")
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
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **The isolation forest finds the most rare plots.** Over three samples of 20,000
#   plots, it finds 39.8% of the cottonwood and willow plots among its top k on average,
#   where k is their number. The autoencoder finds 28.2% and PCA 11.7%, and random order
#   would find about 1%. So the simplest method wins here, and the network beats only PCA.
# * **The order holds in every sample.** The forest finds the most and PCA the fewest in
#   each of the three samples. The shares move a lot between samples: the forest finds
#   between 32.6% and 50.5%. Average precision tells the same story: 0.377 for the
#   forest, 0.207 for the autoencoder, and 0.075 for PCA.
# * **The network beats straight lines at the same idea.** Both rebuild each row, and the
#   autoencoder finds more than PCA in every sample. PCA keeps 38 directions in the first
#   sample, against the network's middle layer of 8.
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
