# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tabular regression template
#
# How well can you predict a number, such as a price or a grade, from the other columns
# in a table? A good guess lets you plan, price, or spot cases that look unusual. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It also tells you how far off its guesses tend to be, so you know how
# much to trust them.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top): your file, the column to predict, and the input columns. Then run every cell
# from the top. The demo predicts diamond prices.
#
# The steps:
# 1. Set aside a [test set](../../docs/glossary.md#splitting-and-validation) first, rows
#    that stay unseen until the final score.
# 2. Look at the training data.
# 3. Prepare each column type for the models.
# 4. Compare models with
#    [cross-validation](../../docs/glossary.md#splitting-and-validation), which fits and
#    scores each model on several slices of the training data. The "dummy" model always
#    guesses the average. It is the
#    [baseline](../../docs/glossary.md#splitting-and-validation) every real model must
#    beat.
# 5. [Tune](../../docs/glossary.md#fitting) the model with the best cross-validated
#    score by trying a grid of settings.
# 6. Score the tuned model once on the test set and plot its errors
#    ([residuals](../../docs/glossary.md#scores-for-predicting-numbers)).
# 7. Optional: explain the tuned model with [SHAP](../../docs/glossary.md#fitting),
#    which splits each prediction into one share per input (`EXPLAIN` in `CONFIG`).
#
# Scoring the test set only once matters. A model can learn quirks of the rows it saw
# and do worse on new ones ([overfitting](../../docs/glossary.md#fitting)). Only unseen
# rows show that.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/03-regression/early-warning-grades/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "diamonds",
    # The number column to predict.
    "TARGET": "price",
    # Number columns to use as inputs. Use [] if you have none.
    "NUMERIC": ["carat", "depth", "table", "x", "y", "z"],
    # Text columns whose values have no order, such as color or country.
    "CATEGORICAL": ["color"],
    # Text columns whose values have an order, with the values listed from low to high.
    "ORDINAL": {
        "cut": ["Fair", "Good", "Very Good", "Premium", "Ideal"],
        "clarity": ["I1", "SI2", "SI1", "VS2", "VS1", "VVS2", "VVS1", "IF"],
    },
    # The models to compare. Choose any of: dummy, linear, ridge, lasso, svr,
    # random_forest, hist_gb, xgboost, lightgbm. Keep "dummy" as the baseline.
    # Drop slow ones (svr, random_forest) if a run takes too long. ridge and lasso use a
    # default strength (alpha), so tune it before you judge them.
    "MODELS": ["dummy", "linear", "random_forest", "hist_gb"],
    # The model to tune. None tunes the model with the best cross-validated score in
    # the comparison, so one run chooses the model and then uses the test set once.
    # To choose by hand, name one of MODELS here before your first run. A test score
    # you saw before changing this no longer counts as a clean test.
    "TUNE": None,
    # The settings to try for each model you might tune. Each key is a setting name of
    # that model, and each list holds the values to try. A model with no entry here is
    # fitted with its default settings.
    "TUNE_GRIDS": {
        "hist_gb": {"learning_rate": [0.05, 0.1], "max_leaf_nodes": [15, 31]},
        "random_forest": {"min_samples_leaf": [1, 5]},
        "ridge": {"alpha": [0.1, 1.0, 10.0]},
        "lasso": {"alpha": [0.1, 1.0, 10.0]},
    },
    # The share of rows kept aside for the final test (0.2 = 20%). Raise it to 0.3 if
    # you have only a few hundred rows, so the test score is steadier.
    "TEST_SIZE": 0.2,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
    # True adds the optional "Explain the model" section at the end (SHAP).
    # Set to False for a shorter run when you only need the scores.
    "EXPLAIN": True,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.eda.plots import correlation_heatmap, residual_plot, target_vs_feature_grid
from dskit.tabular.metrics import regression_report
from dskit.tabular.model_selection import compare_models, regressors, tune
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
if "dummy" not in CONFIG["MODELS"]:
    raise ValueError("Include dummy in MODELS to measure the gain over the baseline.")
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

ordinal_columns = list(CONFIG["ORDINAL"])
features = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"] + ordinal_columns
X, y = df[features], df[CONFIG["TARGET"]]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], random_state=settings.SEED
)
print(f"{len(df):,} rows; train {len(X_train):,}, test {len(X_test):,}")

# %% [markdown]
# ## Explore the training set
#
# Look for impossible values first. In the demo, some diamonds have an x, y, or z of
# 0 mm.

# %%
train_rows = X_train.join(y_train)
train_rows.describe(include="all").T

# %%
correlation_heatmap(train_rows[CONFIG["NUMERIC"] + [CONFIG["TARGET"]]])
plt.show()

# %%
if CONFIG["NUMERIC"]:
    target_vs_feature_grid(CONFIG["TARGET"], train_rows, CONFIG["NUMERIC"], "numeric", num_cols=3)
text_columns = CONFIG["CATEGORICAL"] + ordinal_columns
if text_columns:
    target_vs_feature_grid(CONFIG["TARGET"], train_rows, text_columns, "categorical", num_cols=3)

# %% [markdown]
# ## Compare models
#
# First place sets which model to try. A small gap compared with the variation
# between folds gives little reason to expect that order on new data.
#
# Each score is the error on slices of the training rows the model did not fit on.
# [RMSE](../../docs/glossary.md#scores-for-predicting-numbers) (root mean squared error)
# is the typical size of a miss, in the target's units. Lower is better, and a real
# model should sit well below the dummy. The `std` column shows how much the score moves
# from slice to slice. A lopsided target such as price handicaps straight-line models.
# Wrapping one in scikit-learn's
# `TransformedTargetRegressor(func=np.log, inverse_func=np.exp)` often makes it
# competitive.

# %%
preprocessor = build_preprocessor(
    CONFIG["NUMERIC"],
    CONFIG["CATEGORICAL"],
    ordinal_columns,
    ordinal_categories=[CONFIG["ORDINAL"][column] for column in ordinal_columns] or "auto",
)
comparison = compare_models(regressors(CONFIG["MODELS"]), X_train, y_train, preprocessor)
comparison

# %% [markdown]
# ## Tune one model and evaluate on the test set
#
# The model to tune is the real model with the best cross-validated score above, unless
# you named one in `TUNE`. The test table puts the dummy first, so you can see how much
# the tuned model gains on rows neither has seen.
#
# [MAE](../../docs/glossary.md#scores-for-predicting-numbers) (mean absolute error) is
# the average miss, in the target's units. RMSE weighs big misses more.
# [R²](../../docs/glossary.md#scores-for-predicting-numbers) is the share of the
# target's ups and downs the model explains. 1 is perfect, and 0 is no better than the
# average. In the residual plot, a shapeless cloud around zero is good. A curve or a
# funnel means the model misses a pattern.

# %%
real_models = [name for name in comparison.index if name != "dummy"]
if not real_models:
    raise ValueError(
        "MODELS holds only the dummy, so there is no model to tune. "
        "Add a real model to MODELS, such as 'linear'."
    )
# The comparison lists the best model first.
model_name = CONFIG["TUNE"] or real_models[0]
search_space = CONFIG["TUNE_GRIDS"].get(model_name, {})
print("model to tune:", model_name)
# The pipeline names its model step "model". FAST mode tries only the first value.
grid = {}
for setting, values in search_space.items():
    grid[f"model__{setting}"] = values[:1] if settings.FAST else values

pipeline = make_pipeline(preprocessor, regressors([model_name])[model_name])
search = tune(pipeline, grid, X_train, y_train)
print("best parameters:", search.best_params_)

y_pred = search.best_estimator_.predict(X_test)
# The baseline: always guess the training average.
dummy = make_pipeline(preprocessor, regressors(["dummy"])["dummy"]).fit(X_train, y_train)
pd.DataFrame(
    {
        "dummy (the average)": regression_report(y_test, dummy.predict(X_test)),
        f"tuned {model_name}": regression_report(y_test, y_pred),
    }
).T

# %%
residual_plot(y_test, y_pred, title=f"Residuals: tuned {model_name}")
plt.show()

# %% [markdown]
# ## Explain the model (optional)
#
# This section answers "why did the model predict that?". Set `EXPLAIN` to `False` in
# `CONFIG` to skip it. It uses SHAP, which splits each prediction into a
# [contribution](../../docs/glossary.md#fitting) from each input. The average prediction
# (the base value) plus the contributions add up to the prediction.
#
# SHAP explains the whole pipeline (column preparation plus model) on your original
# columns. So it works for any model in `MODELS`, and text columns keep their own names.
# Every explanation uses test rows the model never trained on.

# %%
if CONFIG["EXPLAIN"]:
    import numpy as np
    from IPython.display import display
    from sklearn.inspection import permutation_importance

    from dskit._progress import plain_progress_bars

    # SHAP imports tqdm.auto, which warns in Jupyter without widgets.
    plain_progress_bars()
    from dskit.explain import (
        additivity_gap,
        dependence_table,
        shap_importance,
        shap_row,
        shap_values_for,
        top_inputs_agree,
    )

    def push_plot(table, value, label, title, ax):
        """Horizontal bars pushing right (up) or left (down) from zero."""
        table = table.iloc[::-1]
        colors = np.where(table[value] > 0, "tab:red", "tab:blue")
        ax.barh(table[label].astype(str), table[value], color=colors)
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(title, fontweight="bold")

    model = search.best_estimator_
    # SHAP on 100 test rows (30 in FAST mode) keeps the run short. The training rows
    # (the background) set the average prediction that each explanation starts from.
    explain_rows = X_test.sample(n=min(len(X_test), settings.pick(30, 100)),
                                 random_state=settings.SEED)  # fmt: skip
    shap_result = shap_values_for(model, explain_rows, background=X_train)
    largest_gap = additivity_gap(shap_result)
    print(f"SHAP explains the tuned {model_name} for {len(explain_rows)} test rows.")
    print(f"base value (average prediction): {shap_result.base_value:,.2f}")
    print(f"additivity check, largest gap: {largest_gap:.1e} (about 0 means the parts add up)")

# %% [markdown]
# ### Which inputs matter most, by two methods
#
# SHAP's ranking is the mean size of each input's contribution. Permutation importance
# shuffles one input on the test set and measures how much RMSE grows. SHAP asks "how
# much does this input move the prediction?". Permutation asks "how much does the model
# need it?". So read the two side by side. Where they differ, trust neither alone.
#
# Each shuffle is random, so `rmse_rise_spread` shows how much the rise moves between
# repeats. An input whose rise is under twice its spread is marked `within_noise`. Do
# not rank those inputs against each other.

# %%
if CONFIG["EXPLAIN"]:
    shap_rank = shap_importance(shap_result)
    shuffled = permutation_importance(model, X_test, y_test,
                                      scoring="neg_root_mean_squared_error",
                                      n_repeats=settings.pick(2, 5),
                                      random_state=settings.SEED)  # fmt: skip
    permutation_rank = pd.DataFrame(
        {"feature": X_test.columns, "rmse_rise": shuffled.importances_mean,
         "rmse_rise_spread": shuffled.importances_std}
    ).sort_values("rmse_rise", ascending=False, ignore_index=True)  # fmt: skip
    permutation_rank["within_noise"] = (
        permutation_rank["rmse_rise"] < 2 * permutation_rank["rmse_rise_spread"]
    )

    ranks = shap_rank.assign(shap_rank=shap_rank.index + 1).merge(
        permutation_rank.assign(perm_rank=permutation_rank.index + 1), on="feature"
    )
    display(ranks.set_index("feature").round(3))

    shared_top = top_inputs_agree(shap_rank, permutation_rank)
    print(f"top 3 inputs shared by SHAP and permutation: {shared_top:.2f}")
    print("top 5 by SHAP:", ", ".join(shap_rank["feature"].head(5)))
    print("top 5 by permutation:", ", ".join(permutation_rank["feature"].head(5)))
    moved = ranks.loc[ranks["shap_rank"] != ranks["perm_rank"], "feature"]
    print("inputs ranked differently (1 place or more):", ", ".join(moved) or "none")
    noisy = permutation_rank.loc[permutation_rank["within_noise"], "feature"]
    print("rise under twice its spread (do not rank these):", ", ".join(noisy) or "none")

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    push_plot(shap_rank, "mean_abs_shap", "feature", "SHAP: mean size of contribution", axes[0])
    push_plot(permutation_rank, "rmse_rise", "feature", "Permutation: RMSE rise (test)", axes[1])
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### How the top input moves the prediction
#
# Each dot is one test row: its value of the top input against that input's
# contribution. Above the line the input pushes the prediction up, below it down.
# For a text column, the bars show the average contribution of each value.

# %%
if CONFIG["EXPLAIN"]:
    top_input = shap_rank["feature"].iloc[0]
    dependence = dependence_table(shap_result, top_input)
    fig, ax = plt.subplots(figsize=(7, 4))
    if pd.api.types.is_numeric_dtype(dependence[top_input]):
        ax.scatter(dependence[top_input], dependence["contribution"], alpha=0.5, color="tab:blue")
        ax.axhline(0, color="black", linewidth=0.8)
        ax.set_xlabel(top_input)
        ax.set_ylabel(f"contribution to {CONFIG['TARGET']}")
    else:
        by_value = dependence.groupby(top_input)["contribution"].mean()
        by_value = by_value.sort_values(ascending=False).rename("contribution").reset_index()
        push_plot(by_value, "contribution", top_input, "", ax)
    ax.set_title(f"SHAP dependence: {top_input}", fontweight="bold")
    plt.tight_layout()
    plt.show()

# %% [markdown]
# ### Single rows
#
# Two test rows: the lowest and the highest prediction among the explained rows. Red
# bars push the prediction up, blue bars push it down. The base value plus the bars
# adds up to the prediction. For a second, rougher view of one row, see LIME in
# `docs/explaining-models.md`.

# %%
if CONFIG["EXPLAIN"]:
    predictions = pd.Series(shap_result.model_output)
    picks = {
        "lowest prediction": int(predictions.idxmin()),
        "highest prediction": int(predictions.idxmax()),
    }
    fig, axes = plt.subplots(1, len(picks), figsize=(13, 3.6))
    for (label, row), ax in zip(picks.items(), axes, strict=True):
        title = f"SHAP, {label} ({predictions[row]:,.0f})"
        push_plot(shap_row(shap_result, row), "contribution", "feature", title, ax)
    plt.tight_layout()
    plt.show()

# %% [markdown]
# **Read this before you report it.** SHAP explains the model, not the world.
# A large contribution is not a cause. Inputs that move together share credit in ways
# that can mislead. In the diamond demo, `carat`, `x`, `y`, and `z` all measure size, so
# the credit for size is split among them. Report them as one group (size), not as a
# ranking among themselves. Say where SHAP and permutation importance disagree.
