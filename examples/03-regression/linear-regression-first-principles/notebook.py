# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Least squares from first principles: search for the line, then solve for it
#
# This notebook shows what a computer does when it "fits a line" through data. Knowing
# that makes a regression less of a black box. It also shows you why some fits go wrong.
#
# `LinearRegression().fit()` hides a small amount of algebra. Here you watch that
# algebra work on real data: predict a penguin's body mass from its flipper length.
#
# You start the slow way. Try thousands of candidate lines and keep the one with the
# smallest total squared error. That is least squares: the best line is the one whose
# squared misses add up to the least. It also shows why there is exactly one best line.
# Then you get the same line exactly, with a little algebra, and check it against
# scikit-learn. Finally, the matrix form of the same idea fits a model with four inputs.
#
# **Data:** Palmer penguins (Gorman, Williams, and Fraser, 2014), CC0, loaded through
# seaborn.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from dskit.data import load_dataset
from dskit.tabular import ols

pd.set_option("display.precision", 4)

# %%
penguins = load_dataset("penguins").dropna().reset_index(drop=True)
flipper = penguins["flipper_length_mm"].to_numpy(dtype=float)
mass = penguins["body_mass_g"].to_numpy(dtype=float)
print(f"{len(penguins)} penguins")

fig, ax = plt.subplots()
ax.scatter(flipper, mass, alpha=0.6)
ax.set(xlabel="Flipper length (mm)", ylabel="Body mass (g)",
       title="Penguins with longer flippers weigh more")  # fmt: skip
plt.show()

# %% [markdown]
# ## Search: try many lines
#
# A line is `mass = slope * flipper + intercept`. The slope is the difference in grams
# for each extra millimeter of flipper. The intercept is where the line crosses zero
# flipper length. No penguin has a zero flipper, so the intercept has no real meaning.
# Its error on one penguin is the gap between the line and that penguin's real mass.
# Least squares scores a line by the sum of squared errors (SSE). Squaring makes every
# miss positive and punishes big misses more:
#
# $$
# \text{SSE} = \sum_k (\text{slope} \cdot x_k + \text{intercept} - y_k)^2
# $$
#
# Score every pair on a grid of slopes and intercepts, and keep the lowest.

# %%
slopes = np.linspace(0, 100, 201)  # grams per extra millimeter of flipper
intercepts = np.linspace(-15_000, 5_000, 201)  # grams
sse_grid = ols.sse_surface(flipper, mass, slopes, intercepts)

slope_index, intercept_index = np.unravel_index(sse_grid.argmin(), sse_grid.shape)
grid_slope, grid_intercept = slopes[slope_index], intercepts[intercept_index]
print(f"{sse_grid.size:,} candidate lines")
print(f"best line on the grid: slope {grid_slope:.1f} g/mm, intercept {grid_intercept:,.0f} g")

# %%
fig, ax = plt.subplots(figsize=(8, 5))
levels = np.sort(np.quantile(sse_grid, [0.001, 0.01, 0.03, 0.1, 0.3, 0.6]))
contours = ax.contour(slopes, intercepts, sse_grid.T, levels=levels, cmap="viridis")
ax.clabel(contours, fmt=lambda level: f"{level:.1e}", fontsize=8)
ax.scatter(grid_slope, grid_intercept, color="red", zorder=5, label="lowest grid point")
ax.set(xlabel="Slope (g per mm)", ylabel="Intercept (g)",
       title="Sum of squared errors over the grid")  # fmt: skip
ax.legend()
plt.show()

# %% [markdown]
# The low region is a long, thin diagonal valley, not a round bowl. A steeper slope can
# be partly made up for by a lower intercept, because flipper lengths sit near 200 mm,
# far from 0. Centering flipper length (subtracting its mean) would make the valley
# round. So the two settings are tied together, and you have to find them at the same
# time. The grid answer is also only as fine as the grid. The next step finds the exact
# bottom.
#
# ## Solve: find the bottom exactly
#
# At the bottom of the valley the SSE stops changing in both directions. A derivative
# measures how fast the SSE changes as you nudge one setting. Setting both derivatives
# to zero gives two equations with two unknowns:
#
# $$
# \begin{bmatrix} \sum x_k^2 & \sum x_k \\ \sum x_k & n \end{bmatrix}
# \begin{bmatrix} \text{slope} \\ \text{intercept} \end{bmatrix}
# = \begin{bmatrix} \sum x_k y_k \\ \sum y_k \end{bmatrix}
# $$
#
# `np.linalg.solve` solves that pair directly.
# The cell also compares the line with a baseline that predicts the mean mass for every penguin.
# The score is RMSE (root mean squared error), the typical miss in grams.

# %%
lhs = np.array([[np.sum(flipper**2), np.sum(flipper)],
                [np.sum(flipper), len(flipper)]])  # fmt: skip
rhs = np.array([np.sum(flipper * mass), np.sum(mass)])
solved_slope, solved_intercept = np.linalg.solve(lhs, rhs)
print(f"exact: slope {solved_slope:.3f} g/mm, intercept {solved_intercept:,.1f} g")
sse_ratio = ols.sse(flipper, mass, grid_slope, grid_intercept) / ols.sse(
    flipper, mass, solved_slope, solved_intercept
)
print(f"the grid line's SSE is {sse_ratio - 1:.1%} above the exact minimum")
# Baseline: predict the mean mass for every penguin. Both are scored on the fitted data.
line_rmse = np.sqrt(ols.sse(flipper, mass, solved_slope, solved_intercept) / len(mass))
mean_rmse = np.sqrt(np.mean((mass - mass.mean()) ** 2))
print(f"in-sample RMSE: line {line_rmse:,.0f} g, predicting the mean {mean_rmse:,.0f} g")

# %% [markdown]
# Solving the two equations by hand gives a shortcut. The slope is the covariance of
# flipper and mass, divided by the variance of flipper. Covariance measures how the two
# move together. Variance measures how much flipper length spreads. The line then
# passes through the two averages.

# %%
shortcut_slope = np.cov(flipper, mass)[0, 1] / np.var(flipper, ddof=1)
shortcut_intercept = mass.mean() - shortcut_slope * flipper.mean()

line_fit = LinearRegression().fit(flipper[:, None], mass)
candidates = {
    "grid search": (grid_slope, grid_intercept),
    "two equations": (solved_slope, solved_intercept),
    "covariance / variance": (shortcut_slope, shortcut_intercept),
    "scikit-learn": (line_fit.coef_[0], line_fit.intercept_),
}
pd.DataFrame(
    {
        name: {
            "slope (g per mm)": slope,
            "intercept (g)": intercept,
            "SSE": ols.sse(flipper, mass, slope, intercept),
        }
        for name, (slope, intercept) in candidates.items()
    }
).T

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].scatter(flipper, mass, alpha=0.6)
grid_x = np.linspace(flipper.min(), flipper.max(), 100)
axes[0].plot(grid_x, solved_slope * grid_x + solved_intercept, color="red", lw=2.5)
axes[0].set(xlabel="Flipper length (mm)", ylabel="Body mass (g)", title="The least squares line")

# One slice through the valley: vary the slope, keep the best intercept
nearby = np.linspace(solved_slope - 5, solved_slope + 5, 101)
axes[1].plot(nearby, ols.sse_curve(flipper, mass, slopes=nearby, intercept=solved_intercept))
axes[1].scatter(solved_slope, ols.sse(flipper, mass, solved_slope, solved_intercept),
                color="red", zorder=5)  # fmt: skip
axes[1].set(xlabel="Slope (g per mm)", ylabel="SSE", title="SSE along the slope, intercept fixed")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Many inputs: the normal equation
#
# With several inputs, the same idea gives one matrix equation, `(X^T X) b = X^T y`. It
# is called the normal equation. `X` is the table of inputs with a first column of ones,
# which stands for the intercept. `X^T` is that table turned on its side (transposed).
# `b` holds the intercept and one coefficient per input. Here the inputs are the three
# body measurements plus a 0/1 column for male.

# %%
inputs = penguins[["flipper_length_mm", "bill_length_mm", "bill_depth_mm"]].assign(
    male=(penguins["sex"] == "Male").astype(float)
)
design = np.column_stack([np.ones(len(inputs)), inputs.to_numpy(dtype=float)])
coef_normal = np.linalg.solve(design.T @ design, design.T @ mass)

multi_fit = LinearRegression().fit(inputs, mass)
pd.DataFrame(
    {
        "normal equation": coef_normal,
        "scikit-learn": np.r_[multi_fit.intercept_, multi_fit.coef_],
    },
    index=["intercept", *inputs.columns],
)

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **A grid search gets close but not exact.** On 333 penguins, the best of 40,401 grid
#   lines has slope 50.0 g per mm and intercept -5,800 g. Its SSE is 1.1% above the true
#   minimum, so its misses add up to slightly more than the best line's. The grid answer
#   is only as fine as the grid.
# * **The exact methods agree.** The two equations, the covariance shortcut, and
#   scikit-learn all give slope 50.15 g per mm and intercept -5,872 g. So each extra
#   millimeter of flipper goes with about 50 g more body mass. The intercept is the line
#   carried down to a zero flipper, so it is not a real mass.
# * **The line beats predicting the mean.** Its RMSE is 392 g, against 804 g for always
#   predicting the mean mass.
#   Both are scored on the same penguins the line was fit to, so the gap is a little
#   optimistic.
# * **Slope and intercept are tied together.** The SSE forms a long diagonal valley, not
#   a round bowl. Changing one shifts the best value of the other, so you solve for both
#   at once.
# * **The normal equation works for many inputs.** It matches scikit-learn to every
#   printed digit, for the intercept and all four coefficients.
# * **With bill size and sex in the model, the flipper slope drops.** It falls from 50.2
#   to 38.8 g per mm, and males weigh 541 g more at the same measurements. The inputs
#   move together, so they share credit. These are associations in one sample of
#   penguins, not causes.
# * **The slopes are in different units, so their sizes cannot be compared directly.**
#   Bill depth's -86.1 is grams per mm, but male's 541 is grams for being male.
# * **Solve the equations with `np.linalg.solve` rather than inverting `X^T X`.**
#   Inverting can lose accuracy when inputs are strongly correlated (they rise and fall
#   together).
#
# ## Reuse
#
# * Functions: `dskit.tabular.ols.sse`, `sse_curve`, `sse_surface`.
# * For applied regression with diagnostics, see
#   `templates/03-regression/ols_diagnostics.py` and `tabular_regression.py`.
