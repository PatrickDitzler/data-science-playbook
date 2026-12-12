# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Embed-and-plot template
#
# What does a table with many columns look like, and do known groups stand apart in it?
# You cannot draw ten columns at once. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It squeezes the columns into a 2D picture. This is called
# [dimensionality reduction](../../docs/glossary.md#patterns-time-and-text). It helps
# you spot groups, odd rows, and mistakes before you model.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA`, `NUMERIC`, and `LABEL`
# first.
# The demo maps 1970s and 1980s cars and colors them by region.
#
# It uses two methods. [PCA](../../docs/glossary.md#patterns-time-and-text) (principal
# component analysis) builds a few new columns, called components. They keep most of
# the variation: how much the rows differ.
# [t-SNE](../../docs/glossary.md#patterns-time-and-text) places similar rows close
# together.
#
# The steps:
# 1. Put number columns on one scale, and turn text columns into 0/1 columns.
# 2. See how much variation each component explains. The scree plot shows each one, and
#    the cumulative plot shows the running total.
# 3. Read the PCA loadings, the weight of each column in each component.
# 4. Draw the PCA and t-SNE pictures side by side.
# 5. Score how well the label's groups separate (the
#    [silhouette score](../../docs/glossary.md#patterns-time-and-text), from -1 to 1,
#    higher is better). The score that counts is on the original scaled columns. t-SNE
#    pulls neighbors together, so a high score in its picture can be the drawing alone.
#
# [Worked examples](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/06-dimensionality-reduction/pca-tsne-visualisation/` and
# `examples/06-dimensionality-reduction/pca-from-scratch/`.
#
# The saved plots and scores come from the earlier demo run. The input checks
# below also apply when you switch to your own file.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "mpg",
    # The mpg demo leaves out rows with missing inputs and reports how many.
    # For your file, agree on the exclusions before setting this to True.
    "DROP_INCOMPLETE": False,
    # The number columns to map. Leave out IDs and the label column.
    "NUMERIC": ["mpg", "displacement", "horsepower", "weight", "acceleration", "model_year"],
    # Text columns to map. Each becomes a set of 0/1 columns first. Use [] for none.
    "CATEGORICAL": [],
    # A column that names a few groups, used only to color the points and to score how
    # well the groups separate. It is never an input.
    # Set to None for no color.
    "LABEL": "origin",
    # Roughly how many neighbors t-SNE looks at for each point (its perplexity). 5 to 50
    # is typical. Low values show small local clumps, high values the broad shape. The
    # picture changes with it, so try two or three values. It must be below the number
    # of rows.
    "PERPLEXITY": 30,
    # t-SNE is slow on big tables, so larger tables are cut to a random sample of this
    # many rows. Lower it if t-SNE takes too long.
    "MAX_ROWS": 5_000,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import exploration_rows
from dskit.reduce.pca import cumulative_variance_plot, embedding_scatter, scree_plot
from dskit.tabular.pipelines import build_preprocessor

columns = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]
table = load_table(CONFIG["DATA"])
df = exploration_rows(
    table,
    columns,
    label=CONFIG["LABEL"],
    drop_incomplete=CONFIG["DATA"] == "mpg" or CONFIG["DROP_INCOMPLETE"],
)
print(f"Rows excluded for missing inputs: {len(table) - len(df):,} of {len(table):,}")
if len(df) > CONFIG["MAX_ROWS"]:
    print(f"Sampling {CONFIG['MAX_ROWS']:,} of {len(df):,} complete rows for the plots.")
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED).reset_index(drop=True)
labels = df[CONFIG["LABEL"]].rename(CONFIG["LABEL"]) if CONFIG["LABEL"] else None


preprocessor = build_preprocessor(CONFIG["NUMERIC"], CONFIG["CATEGORICAL"], [])
X = preprocessor.fit_transform(df[columns])
X = X.toarray() if hasattr(X, "toarray") else X  # 0/1 columns can come back sparse
feature_names = preprocessor.get_feature_names_out()
print(f"{len(df):,} rows, {X.shape[1]} features after encoding")

# %% [markdown]
# ## How many components matter?

# %%
pca_all = PCA(random_state=settings.SEED).fit(X)
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
scree_plot(pca_all.explained_variance_ratio_, ax=axes[0])
cumulative_variance_plot(pca_all.explained_variance_ratio_, ax=axes[1])
plt.tight_layout()
plt.show()

# %%
# Each column's weight in the first components. The prefix num__ marks a number column
# and cat__ a 0/1 column made from a category.
n_show = min(3, X.shape[1])
pd.DataFrame(
    pca_all.components_[:n_show].T,
    index=feature_names,
    columns=[f"PC{i + 1}" for i in range(n_show)],
).round(3)

# %% [markdown]
# ## Two-dimensional pictures

# %%
pca_2d = pca_all.transform(X)[:, :2]
print(f"PC1 and PC2 keep {pca_all.explained_variance_ratio_[:2].sum():.0%} of the variation")
tsne = TSNE(
    n_components=2, perplexity=min(CONFIG["PERPLEXITY"], len(X) - 1), random_state=settings.SEED
)
tsne_2d = tsne.fit_transform(X)
embeddings = {"PCA": pca_2d, "t-SNE": tsne_2d}

fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
for ax, (name, coords) in zip(axes, embeddings.items(), strict=True):
    embedding_scatter(coords, labels, ax=ax, title=name)
plt.tight_layout()
plt.show()

# %%
# Silhouette of the label in the original scaled columns: the real separation.
# The picture scores only say how separated each drawing looks.
if labels is not None:
    # A row with no label belongs to no group, so the scores leave it out.
    known = labels.notna().to_numpy()
    n_groups = labels[known].nunique()
    print(f"rows with no {CONFIG['LABEL']}, left out of the scores: {(~known).sum():,}")
    if 2 <= n_groups <= 20 and n_groups < known.sum():
        scores = {
            "original columns (the one that counts)": silhouette_score(X[known], labels[known])
        }
        for name, coords in embeddings.items():
            scores[f"{name} picture"] = silhouette_score(coords[known], labels[known])
        print(pd.Series(scores, name=f"silhouette of {CONFIG['LABEL']}").to_string())
    else:
        # A measurement has almost as many values as rows, so it names no groups.
        print(
            f"{CONFIG['LABEL']} has {n_groups} different values. The score needs 2 to 20 "
            "groups and more labeled rows than groups. Check LABEL."
        )
