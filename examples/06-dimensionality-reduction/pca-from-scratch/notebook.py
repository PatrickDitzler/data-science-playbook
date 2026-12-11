# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # PCA by hand, and whether one "size" score is worth using for cars
#
# When several columns say nearly the same thing, can one score replace them all? Fewer
# numbers are easier to plot, explain, and feed to a model. But a combined score is only
# worth it if it does a better job than one plain column.
#
# Principal component analysis ([PCA](../../../docs/glossary.md#patterns-time-and-text)) finds new axes that sum up many related columns in
# fewer numbers. Each new axis is a component. In scikit-learn, PCA is usually one line.
# This notebook builds it from the math instead, in five steps:
#
# 1. Standardize each column.
# 2. Work out the covariance matrix, which shows how the columns move together.
# 3. Find its eigenvectors (the new axes) and eigenvalues (how much spread each holds).
#    An eigenvector v of the covariance matrix C satisfies C v = lambda v. So C only
#    stretches v, without turning it. The eigenvalue lambda is the spread of the data
#    along v.
# 4. Sort them from largest to smallest.
# 5. Project the data onto the new axes.
#
# It checks the result against scikit-learn on four penguin measurements. Then it asks
# a practical question about cars. Squeeze four engine and body measurements into one
# "size" score. Does that score predict fuel economy better than one plain column?
#
# **Data:** Palmer penguins (CC0) and UCI Auto MPG (CC BY 4.0), both loaded through
# seaborn.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dskit import settings
from dskit.data import load_dataset
from dskit.reduce.pca import (
    align_signs,
    cumulative_variance_plot,
    explained_variance_table,
    pca_from_scratch,
    scree_plot,
)

pd.set_option("display.precision", 4)

# %% [markdown]
# ## Four penguin measurements, step by step
#
# Bill length, bill depth, flipper length, and body mass all say something about a
# penguin's size and shape. Some of them move together. PCA finds the few directions
# that hold most of the spread.

# %%
measures = ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"]
penguins = load_dataset("penguins").dropna(subset=measures)
penguin_values = penguins[measures].to_numpy(dtype=float)
print(f"{len(penguins)} penguins, {penguin_values.shape[1]} measurements")

# %% [markdown]
# **Step 1: standardize.** A z-score says how many
# [standard deviations](../../../docs/glossary.md#statistics) a value sits from the column average. This puts
# grams and millimeters on one scale, so no column wins only because its numbers are
# bigger.
#
# **Step 2: covariance.** Covariance measures how two columns rise and fall together.
# For standardized data, the covariance matrix equals the correlation matrix. It has 1
# on the diagonal and values from -1 to 1 elsewhere.
#
# **Details:** Every z-score here uses the sample standard deviation (`ddof=1`,
# dividing by n - 1). That is the same divisor `np.cov` uses. If you mix `ddof=0`
# z-scores with `np.cov`, the diagonal becomes `n/(n-1)` instead of exactly 1.

# %%
standardized = (penguin_values - penguin_values.mean(axis=0)) / penguin_values.std(axis=0, ddof=1)
covariance = np.cov(standardized, rowvar=False)  # rowvar=False: one variable per column
pd.DataFrame(covariance, index=measures, columns=measures)

# %% [markdown]
# **Steps 3 and 4: eigenvectors, sorted.** `np.linalg.eigh` is made for symmetric
# matrices such as this one. It always returns real numbers. It sorts the eigenvalues
# from smallest to largest, so reverse both outputs to put the main direction first.

# %%
eigenvalues, eigenvectors = np.linalg.eigh(covariance)
eigenvalues, eigenvectors = eigenvalues[::-1], eigenvectors[:, ::-1]
components = [f"PC{i + 1}" for i in range(len(eigenvalues))]
print("eigenvalues, largest first:", eigenvalues.round(4))
pd.DataFrame(eigenvectors, index=measures, columns=components)

# %% [markdown]
# **Step 5: project.** Each penguin's position on the new axes (its scores) is the
# standardized table times the eigenvectors. You can read the share of spread each
# component holds from the eigenvalues. The variance of the scores gives the same share.

# %%
scores = standardized @ eigenvectors
score_variance = scores.var(axis=0, ddof=1)
share = pd.DataFrame(
    {
        "from eigenvalues": eigenvalues / eigenvalues.sum(),
        "from score variance": score_variance / score_variance.sum(),
    },
    index=components,
)
share["cumulative"] = share["from eigenvalues"].cumsum()
share

# %% [markdown]
# ## Check against scikit-learn
#
# An axis pointing one way is as valid as the same axis pointing the other way. So
# scikit-learn and NumPy can return a component with opposite signs. `align_signs` flips
# each scikit-learn component to point the same way as the hand-built one before
# comparing.

# %%
sklearn_pca = PCA().fit(standardized)
sklearn_scores = sklearn_pca.transform(standardized)
comparison = pd.DataFrame(
    {
        "variance share (scikit-learn)": sklearn_pca.explained_variance_ratio_,
        "variance share (by hand)": eigenvalues / eigenvalues.sum(),
        "same scores as returned": [
            np.allclose(sklearn_scores[:, i], scores[:, i]) for i in range(len(components))
        ],
        "same scores after sign alignment": [
            np.allclose(align_signs(sklearn_scores[:, i], scores[:, i]), scores[:, i])
            for i in range(len(components))
        ],
    },
    index=components,
)
comparison

# %%
fig, ax = plt.subplots(figsize=(7, 5))
for species, rows in penguins.groupby("species").groups.items():
    positions = penguins.index.get_indexer(rows)
    ax.scatter(scores[positions, 0], scores[positions, 1], alpha=0.6, label=species)
ax.set(xlabel="PC1", ylabel="PC2", title="Penguins on the first two components")
ax.legend()
plt.show()

# %% [markdown]
# ## The packaged version
#
# The same steps live in `dskit.reduce.pca.pca_from_scratch`. It also fixes the sign:
# the largest loading is always positive. A loading is how much each original column
# counts in a component. Fixing the sign means the output agrees across libraries and
# versions, which may return either direction.

# %%
penguin_pca = pca_from_scratch(penguins[measures])
print("matches the step-by-step scores:",
      np.allclose(penguin_pca.scores, align_signs(scores, penguin_pca.scores)))  # fmt: skip
penguin_pca.loadings()

# %% [markdown]
# ## A size score for cars
#
# Cylinders, displacement, horsepower, and weight all describe how big and powerful a
# car is. Their first component is a single "size" score. Use it as the only input to a
# straight-line regression that predicts fuel economy (miles per gallon).
#
# The scree plot shows the share of spread each component holds, largest first. The
# cumulative plot adds them up, with a line at 90%. A steep drop after the first bar
# means one number captures most of the story.

# %%
cars = load_dataset("mpg").dropna()
car_columns = ["cylinders", "displacement", "horsepower", "weight"]
cars[["mpg", *car_columns]].describe()

# %%
car_pca = pca_from_scratch(cars[car_columns])
size_score = car_pca.scores[:, 0]  # signs fixed so every loading on PC1 is positive

fig, axes = plt.subplots(1, 2, figsize=(12, 4))
scree_plot(car_pca.explained_variance_ratio, ax=axes[0], title="Scree plot: car measurements")
cumulative_variance_plot(car_pca.explained_variance_ratio, threshold=0.9, ax=axes[1])
plt.tight_layout()
plt.show()
car_pca.loadings()

# %%
explained_variance_table(car_pca.eigenvalues)

# %% [markdown]
# ### Fitting the line by hand
#
# The least-squares line ([OLS](../../../docs/glossary.md#scores-for-predicting-numbers)) is the one with the smallest sum of squared prediction errors.
# With one input, its slope is the covariance of input and target divided by the
# variance of the input. The line always passes through the two averages, which gives
# the intercept.

# %%
mpg = cars["mpg"].to_numpy(dtype=float)
slope = np.cov(size_score, mpg)[0, 1] / np.var(size_score, ddof=1)
intercept = mpg.mean() - slope * size_score.mean()

sklearn_line = LinearRegression().fit(size_score[:, None], mpg)
sklearn_slope, sklearn_intercept = sklearn_line.coef_[0], sklearn_line.intercept_
print(f"by hand:      mpg = {intercept:.3f} {slope:+.3f} x size score")
print(f"scikit-learn: mpg = {sklearn_intercept:.3f} {sklearn_slope:+.3f} x size score")
print("match:", np.isclose(slope, sklearn_slope) and np.isclose(intercept, sklearn_intercept))

# %%
fig, ax = plt.subplots(figsize=(7, 5))
ax.scatter(size_score, mpg, alpha=0.5)
score_range = np.linspace(size_score.min(), size_score.max(), 50)
ax.plot(score_range, intercept + slope * score_range, color="black")
ax.set(xlabel="size score (PC1)", ylabel="miles per gallon",
       title="Fuel economy against the size score")  # fmt: skip
plt.show()

# %% [markdown]
# ### Is the size score worth it?
#
# Compare three models. One uses the size score. One uses weight alone, the simplest
# rival. One uses all four columns. The first row of the table is the baseline, which
# always guesses the average mpg. Score each on the cars it was fitted on (in sample).
# Then score each by [cross-validation](../../../docs/glossary.md#splitting-and-validation). It splits the cars into parts called folds. Each
# fold takes a turn as unseen test cars while the model fits on the rest. Scaling and
# PCA are refitted inside each fold, so the held-out cars never help build the score.
#
# The rows of this table are sorted by model year. Plain `cv=5` would cut it into five
# blocks of years. So the folds are shuffled with a fixed seed.
#
# [R-squared](../../../docs/glossary.md#scores-for-predicting-numbers) is the share of the spread in mpg the model explains.
# [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers) (root mean squared error) is the typical size of a prediction error, in
# mpg. The last column is the standard deviation (SD) of the RMSE across the folds: how
# much the score moves from one fold to the next.

# %%
print("rows sorted by model year:", cars["model_year"].is_monotonic_increasing)
folds = KFold(n_splits=settings.CV_FOLDS, shuffle=True, random_state=settings.SEED)
size_score_model = make_pipeline(StandardScaler(), PCA(n_components=1), LinearRegression())
models = {
    "baseline (always the average)": (car_columns, DummyRegressor()),
    "size score (PC1 of four)": (car_columns, size_score_model),
    "weight alone": (["weight"], make_pipeline(StandardScaler(), LinearRegression())),
    "all four columns": (car_columns, make_pipeline(StandardScaler(), LinearRegression())),
}
rows = {}
for name, (columns, pipeline) in models.items():
    fitted = pipeline.fit(cars[columns], mpg)
    cv_rmse = -cross_val_score(pipeline, cars[columns], mpg, cv=folds,
                               scoring="neg_root_mean_squared_error")  # fmt: skip
    rows[name] = {
        "R-squared (in sample)": r2_score(mpg, fitted.predict(cars[columns])),
        f"RMSE ({settings.CV_FOLDS}-fold CV, shuffled)": cv_rmse.mean(),
        "SD of RMSE across folds": cv_rmse.std(ddof=1),
    }
pd.DataFrame(rows).T

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **The hand-built PCA matches scikit-learn.** On the four penguin measurements, both
#   give the same variance shares and the same scores after sign alignment. Two of the
#   four components came back with the opposite sign, so the alignment step is needed.
# * **Penguins need two numbers, not one.** PC1 holds 68.8% of the spread and PC2
#   another 19.3% (88.2% together). So a single score would leave out much of the
#   spread.
# * **PC1 is overall size, and PC2 is mostly the bill.** On PC1, bill length, flipper
#   length, and body mass load 0.46 to 0.58, and bill depth loads -0.40. On PC2, bill
#   depth loads 0.80 and bill length 0.60.
# * **The four car columns are close to one number.** PC1 holds 92.35% of their spread,
#   and cylinders, displacement, horsepower, and weight all load 0.49 to 0.51. So the
#   size score weighs the four columns about equally.
# * **The fitted line is the same by hand and in scikit-learn.** It is mpg = 23.45 -
#   3.37 x size score. Each one-unit rise in the size score goes with 3.37 fewer miles
#   per gallon.
# * **The size score is not better than weight alone.** It explains 69.0% of the spread
#   in mpg (R-squared), against 69.3% for weight alone and 70.8% for all four columns.
#   With shuffled 5-fold cross-validation the RMSE is 4.36, 4.34, and 4.28 mpg, against
#   7.80 for the baseline that always guesses the average. So each model misses a new
#   car's fuel economy by about 4 mpg, and weight alone is the simplest.
# * **A combined score earns its place only for another reason.** The gaps between the
#   three models are smaller than the spread of each RMSE across the folds (0.32 to
#   0.37 mpg), so the three are a tie. Build a combined score only when you need one
#   number for something else, such as a plot.
# * **Two details matter when you write PCA by hand.** Use the same `ddof` for z-scores
#   and `np.cov`, or every eigenvalue is off by the same small factor. Use
#   `np.linalg.eigh` for a covariance matrix: it returns real numbers, but in ascending
#   order, so reverse them.
#
# ## Reuse
#
# * Template: `templates/06-dimensionality-reduction/embed_and_plot.py`
# * Functions: `dskit.reduce.pca.pca_from_scratch` (with `standardize`,
#   `covariance_matrix`, `sorted_eigen`, `project`, `align_signs`),
#   `explained_variance_table`, `scree_plot`, `cumulative_variance_plot`.
