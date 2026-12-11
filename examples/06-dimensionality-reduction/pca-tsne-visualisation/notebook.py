# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Can a flat picture show the three penguin species apart?
#
# A flat scatter plot is the most direct way to see whether a table holds distinct
# groups. But squeezing many columns onto a page can make groups look clearer, or
# murkier, than they are. This notebook tests how far you can trust such a picture.
#
# Each penguin in the Palmer data has six columns: island, sex, and four body
# measurements. No single scatter plot can show all six at once. So this notebook
# squeezes them into two dimensions, in two ways:
#
# * [PCA](../../../docs/glossary.md#patterns-time-and-text) (principal component
#   analysis), which finds the directions where the data spreads most;
# * [t-SNE](../../../docs/glossary.md#patterns-time-and-text), which keeps close neighbors close.
#
# Each result is an embedding, a form of
# [dimensionality reduction](../../../docs/glossary.md#patterns-time-and-text): every
# penguin becomes one point on a flat map.
#
# It asks which picture separates the species most clearly. The methods never see the
# species labels. It also shows what goes wrong if you skip putting the columns on a
# common scale first.
#
# **Data:** Palmer penguins (Gorman, Williams, and Fraser, 2014), CC0, loaded through
# seaborn. 344 penguins from three islands in the Palmer Archipelago, Antarctica.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from dskit import settings
from dskit.data import load_dataset
from dskit.reduce.pca import cumulative_variance_plot, embedding_scatter, scree_plot

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load and clean

# %%
penguins = load_dataset("penguins")

# Text columns show up as "object" type, which marks them as categories
penguins.info()

# %%
penguins = penguins.dropna().reset_index(drop=True)
print(f"{len(penguins)} complete rows")
penguins["species"].value_counts()

# %% [markdown]
# Keep the species names aside to color the plots. The reductions never see them.
# Island and sex are text, so turn them into 0/1 columns. Sex has two values, so one
# column is enough. Island has three, so it gets one 0/1 column per island. Numbering
# the islands 0, 1, and 2 would add an order that is not there: the third island would
# sit twice as far from the first as the second does.

# %%
true_species = penguins["species"].rename("species")
features = penguins.drop(columns=["species"])
sex_values = sorted(features["sex"].unique())
print(f"sex: 0 is {sex_values[0]}, 1 is {sex_values[1]}")
features["sex"] = (features["sex"] == sex_values[1]).astype(int)
features = pd.get_dummies(features, columns=["island"], dtype=int)
features.describe().T[["mean", "std", "min", "max"]]

# %% [markdown]
# ## Why the columns must be scaled first
#
# PCA looks for the directions where values vary most. Body mass is in grams and varies
# by hundreds. Bill depth varies by a few millimeters. So on the raw columns, the first
# component is little more than body mass.
#
# Standardizing rescales every column to an average of 0 and a
# [standard deviation](../../../docs/glossary.md#statistics) of 1. A standard deviation is the typical distance of a value from the average. Each
# column then starts with equal weight.
#
# The table below shows each column's loading on the raw components. A loading is how
# much a column counts in a component, from -1 to 1.

# %%
pca_raw = PCA(n_components=2, random_state=settings.SEED).fit(features)
pd.DataFrame(
    pca_raw.components_.T, index=features.columns, columns=["PC1 (raw)", "PC2 (raw)"]
).round(3)

# %%
features_scaled = StandardScaler().fit_transform(features)

# %% [markdown]
# ## PCA
#
# The explained variance ratio is the share of the total spread each component keeps.
# The scree plot shows those shares, largest first. The cumulative plot adds them up.

# %%
pca = PCA(n_components=2, random_state=settings.SEED)
pca_xy = pca.fit_transform(features_scaled)

variance_share = pca.explained_variance_ratio_
print("explained variance ratio:", variance_share.round(3), f"(total {variance_share.sum():.1%})")
print(f"raw columns, PC1 alone: {pca_raw.explained_variance_ratio_[0]:.2%}")

# %%
pca_all = PCA(random_state=settings.SEED).fit(features_scaled)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
scree_plot(pca_all.explained_variance_ratio_, ax=axes[0])
cumulative_variance_plot(pca_all.explained_variance_ratio_, ax=axes[1])
plt.tight_layout()
plt.show()

# %%
pd.DataFrame(pca.components_.T, index=features.columns, columns=["PC1", "PC2"]).round(3)

# %% [markdown]
# ## t-SNE
#
# t-SNE places points so that close neighbors in the scaled columns stay close in two
# dimensions. It often draws separate islands of points. The islands, and the gaps
# between them, carry no meaning on their own. Nor does the size of each island. t-SNE
# can split one smooth group into islands, or push two similar groups far apart. Use it
# to see structure, not to measure it.

# %%
tsne = TSNE(n_components=2, random_state=settings.SEED)
tsne_xy = tsne.fit_transform(features_scaled)

# %% [markdown]
# ## A second look: measurements only
#
# Island and sex are 0/1 columns. After scaling, each one counts as much as a body
# measurement, and island has three of them. They can split each species into separate
# clumps of points. So you repeat both methods on the four body measurements alone. That
# shows how much of the pattern comes from island and sex.

# %%
measurements = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
measurements_scaled = StandardScaler().fit_transform(features[measurements])
pca_measurements = PCA(n_components=2, random_state=settings.SEED).fit(measurements_scaled)
print("explained variance ratio, measurements only:",
      pca_measurements.explained_variance_ratio_.round(3))  # fmt: skip
pca_xy_measures = pca_measurements.transform(measurements_scaled)
tsne_xy_measures = tsne.fit_transform(measurements_scaled)

# %% [markdown]
# ## Compare the pictures
#
# As well as looking, you can score each picture with the
# [silhouette score](../../../docs/glossary.md#patterns-time-and-text) of the true
# species. It asks: is each penguin closer to its own species than to the nearest other
# one? 1 means perfectly separated. 0 means overlapping.
#
# Take care with t-SNE here. It pulls neighbors together, so its 2D silhouette shows how
# separated the picture *looks*. It does not show that the species are easier to tell
# apart. The fair reference is the silhouette in the columns each method starts from.
# That is the original space, before any reduction.

# %%
embeddings = {
    "PCA (scaled)": pca_xy,
    "t-SNE": tsne_xy,
    "PCA (raw columns)": pca_raw.transform(features),
    "PCA, measurements only": pca_xy_measures,
    "t-SNE, measurements only": tsne_xy_measures,
}

fig, axes = plt.subplots(1, 5, figsize=(25, 5))
for ax, (name, coords) in zip(axes.flat, embeddings.items(), strict=True):
    embedding_scatter(coords, true_species, ax=ax, title=name)
plt.tight_layout()
plt.show()

# %%
# The columns each picture was made from: its original space
input_columns = {
    "PCA (scaled)": "six columns, scaled",
    "t-SNE": "six columns, scaled",
    "PCA (raw columns)": "six columns, raw",
    "PCA, measurements only": "four measurements, scaled",
    "t-SNE, measurements only": "four measurements, scaled",
}
original_spaces = {
    "six columns, scaled": features_scaled,
    "six columns, raw": features,
    "four measurements, scaled": measurements_scaled,
}
# Gentoo stands apart everywhere, so also score the two species that overlap
adelie_chinstrap = true_species.isin(["Adelie", "Chinstrap"]).to_numpy()

original_silhouette = {
    name: silhouette_score(space, true_species) for name, space in original_spaces.items()
}

species_silhouette = pd.DataFrame(
    {
        "input columns": input_columns,
        "silhouette, original space": {
            name: original_silhouette[space_name] for name, space_name in input_columns.items()
        },
        "silhouette, 2D picture": {
            name: silhouette_score(coords, true_species) for name, coords in embeddings.items()
        },
        "Adelie vs Chinstrap, original space": {
            name: silhouette_score(
                np.asarray(original_spaces[space_name])[adelie_chinstrap],
                true_species[adelie_chinstrap],
            )
            for name, space_name in input_columns.items()
        },
        "Adelie vs Chinstrap, 2D picture": {
            name: silhouette_score(coords[adelie_chinstrap], true_species[adelie_chinstrap])
            for name, coords in embeddings.items()
        },
    }
)
species_silhouette

# %% [markdown]
# t-SNE has one main setting, the
# [perplexity](../../../docs/glossary.md#patterns-time-and-text): roughly how many
# neighbors each point tries to keep close. The default is 30. The picture, and its silhouette, change with
# it. PCA has no such setting.

# %%
perplexity_rows = {}
for perplexity in [5, 15, 30, 50]:
    coords = TSNE(n_components=2, perplexity=perplexity, random_state=settings.SEED).fit_transform(
        features_scaled
    )
    perplexity_rows[perplexity] = {
        "t-SNE, six columns": silhouette_score(coords, true_species),
        "PCA, six columns (no setting)": silhouette_score(pca_xy, true_species),
    }
pd.DataFrame(perplexity_rows).T.rename_axis("perplexity")

# %% [markdown]
# Within a species, the six-column t-SNE picture shows several clumps. Island and sex
# are the 0/1 columns, so both are suspects. First check which species live where.

# %%
sex, island = penguins["sex"], penguins["island"]
pd.crosstab(true_species, island)

# %%
# Do the clumps line up with sex, island, or both?
groupings = {
    "species": true_species,
    "species / sex": true_species + " / " + sex,
    "species / island": true_species + " / " + island,
    "species / island / sex": true_species + " / " + island + " / " + sex,
}
pd.DataFrame(
    {
        "six columns, original space": {
            name: silhouette_score(features_scaled, labels) for name, labels in groupings.items()
        },
        "six columns, t-SNE picture": {
            name: silhouette_score(tsne_xy, labels) for name, labels in groupings.items()
        },
        "four measurements, original space": {
            name: silhouette_score(measurements_scaled, labels)
            for name, labels in groupings.items()
        },
        "four measurements, t-SNE picture": {
            name: silhouette_score(tsne_xy_measures, labels) for name, labels in groupings.items()
        },
    }
).rename_axis("groups")

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **You must scale the columns first.** On the raw columns, PC1 is body mass alone
#   (loading 1.000) and holds 99.99% of the variance, because grams dwarf millimeters.
#   That picture has the lowest species silhouette of all (0.15, against 0.37 for PCA on
#   the scaled columns), so the species overlap heavily in it. After standardizing, two
#   components keep 68.2% of the variance of all six columns.
# * **Gentoo penguins stand apart under every scaled method.** Only Adelie and Chinstrap
#   overlap, so the notebook also scores that pair alone.
# * **Adelie and Chinstrap only look clearly separated in t-SNE on the four
#   measurements.** Their pair silhouette is 0.54 in that picture, against 0.32 in PCA
#   of the same columns and 0.37 in those columns before any drawing. So the extra gap
#   is in the drawing, not in the data.
# * **With all six columns, the Adelie and Chinstrap pair overlaps more.** It scores
#   0.21 before drawing, 0.22 in PCA, and 0.25 in t-SNE. The four measurements alone
#   score 0.37 before drawing.
# * **Island and sex together split each species into clumps.** In the six-column t-SNE
#   picture, species, island, and sex together score 0.81, against 0.30 for species
#   alone. Species with sex scores 0.42 and species with island 0.38, so each explains
#   part of the clumps. Only Adelie penguins live on more than one island: all Chinstrap
#   are on Dream and all Gentoo on Biscoe.
# * **The four body measurements separate the species best.** Measured in the original
#   columns, their species silhouette is 0.44, against 0.34 for all six scaled columns.
#   PCA to two dimensions keeps almost all of it (0.43).
# * **t-SNE looks clearest only on the four measurements, and only in the drawing.** Its
#   picture of the four measurements scores 0.64, but the same species score 0.44 in the
#   columns t-SNE started from. t-SNE pulls neighbors together, so the gap is in the
#   drawing, not the data.
# * **On the six scaled columns, the t-SNE score moves with the perplexity.** t-SNE
#   scores 0.30 at the default perplexity of 30, and from 0.26 to 0.35 at perplexities
#   from 5 to 50. PCA has no such setting and scores 0.37. These scores say how
#   separated each picture looks, not which method is better.
# * **Decide which columns describe what you want to see before you reduce.** Take care
#   with categories turned into 0/1 columns. Scaling gives each one as much weight as a
#   real measurement.
#
# ## Reuse
#
# * Template: `templates/06-dimensionality-reduction/embed_and_plot.py`
# * Functions: `dskit.reduce.pca.embedding_scatter`, `scree_plot`,
#   `cumulative_variance_plot`.
