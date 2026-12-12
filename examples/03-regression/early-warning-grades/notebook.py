# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How early can a school flag students at risk?
#
# If a school waits for the final exam to find out who is struggling, it has waited
# too long. This notebook asks how well you can predict a student's final math grade
# (`G3`, on a 0-20 scale). The school year has three terms. You try at three moments:
#
# * **at enrollment**, from background, habits, and past failures alone;
# * **after the first term**, when the first-term grade (`G1`) is known;
# * **after the second term**, when `G2` is known too, about two-thirds of the way
#   through the year.
#
# The survey gives no dates for habits or school support. The enrollment comparison
# assumes you could ask about them before classes start. Check that before using the model.
#
# Once a term grade is known, a rule needs no model at all. Copy the latest term grade
# as the final grade. Any model has to beat that rule to be worth using. At
# enrollment no such rule exists, so that is where a model could help most.
#
# A school acts on a yes/no flag, not on a predicted grade. So the test section also
# counts how many students who went on to fail each model would have flagged. Failing
# means `G3` below 10, the pass mark. The scores for that (recall and precision) are
# explained in the test section.
#
# **Data:** UCI Student Performance (mathematics course), Cortez and Silva (2008),
# licensed CC BY 4.0. 395 students from two Portuguese secondary schools.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import Lasso, LinearRegression
from sklearn.model_selection import ParameterGrid, train_test_split
from sklearn.svm import SVR

from dskit import settings
from dskit._progress import plain_progress_bars
from dskit.data import load_dataset
from dskit.eda.plots import (
    correlation_heatmap,
    residual_plot,
    target_vs_feature_grid,
)
from dskit.eda.summaries import value_counts_table
from dskit.explain import (
    additivity_gap,
    dependence_table,
    lime_stability,
    lime_tabular_row,
    lime_weight_spread,
    shap_importance,
    shap_row,
    shap_values_for,
    top_inputs_agree,
)
from dskit.tabular.metrics import regression_report
from dskit.tabular.model_selection import compare_models, tune
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

pd.set_option("display.precision", 3)
plain_progress_bars()  # SHAP imports tqdm.auto, which warns in Jupyter without widgets

# %% [markdown]
# ## Load and split
#
# Hold back a fifth of the students as a test set (a train/test split). They stand in
# for next year's students, whom no model has seen. Set them aside before you explore
# anything. Then nothing you see in them can sway which features you pick. Features are
# the inputs a model uses.

# %%
students = load_dataset("student_performance")
target_col = "G3"
target_attribute = students[target_col].copy()
potential_features = students.drop([target_col], axis=1)

X_train, X_test, y_train, y_test = train_test_split(
    potential_features, target_attribute, test_size=0.2, random_state=settings.SEED
)
train = X_train.join(y_train)
print(f"train: {len(X_train)} students, test: {len(X_test)} students")

# %%
train.info()

# %% [markdown]
# ## Explore the training set
#
# The columns fall into three groups. Each group gets its own plot type here and its own
# preparation later:
#
# * **numerical:** real amounts, such as age;
# * **categorical:** labels with no order, such as school;
# * **ordinal:** small number scales where order matters but the gaps may not be equal,
#   such as study time from 1 to 4.
#
# The heatmap below shows correlation: how closely two columns move together, from -1
# to 1. Near 0 means no straight-line link.

# %%
numerical_data = ["age", "absences", "G1", "G2"]

categorical_data = ["school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
                    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
                    "nursery", "higher", "internet", "romantic"]  # fmt: skip

ordinal_data = ["Medu", "Fedu", "traveltime", "studytime", "failures", "famrel",
                "freetime", "goout", "Dalc", "Walc", "health"]  # fmt: skip

train[numerical_data].describe()

# %%
train[numerical_data + [target_col]].hist(bins=15, figsize=(12, 8))
plt.show()

# %%
value_counts_table(train, ordinal_data, top=5).pivot_table(
    index="column", columns="value", values="count", aggfunc="sum", fill_value=0
)

# %%
correlation_heatmap(
    train[numerical_data + ordinal_data + [target_col]], title="Correlation heatmap"
)
plt.show()

# %% [markdown]
# One grid per column group shows how each column relates to the final grade.

# %%
_ = target_vs_feature_grid(target_col, train, numerical_data, "numeric", num_cols=4)

# %%
_ = target_vs_feature_grid(target_col, train, categorical_data, "categorical", num_cols=6)

# %%
_ = target_vs_feature_grid(target_col, train, ordinal_data, "ordinal", num_cols=6)

# %% [markdown]
# ## Prepare features
#
# Here are the features you keep, and why:
#
# * **numerical:** age and the earlier term grades. The feature builder below adds
#   workday and weekend alcohol use (`Dalc`, `Walc`) into one `alcohol_total` score.
# * **not used: absences.** The public UCI file has one `absences` column, counted over
#   the whole school year. So you would not know it at enrollment or after term 1 or 2.
#   It also acts like a record of the outcome. In the training set, every student with
#   a final grade of 0 has 0 recorded absences (next cell). The data does not explain
#   why. Using the yearly count would let the models peek at the
#   end of the year. This is called leakage.
# * **categorical:** school (it stands in for differences between schools) and extra
#   educational support (a sign a student is already struggling). Each label becomes
#   its own 0/1 column (one-hot encoding), since models only take numbers.
# * **ordinal:** past class failures, which track the final grade closely, and weekly
#   study time.

# %%
pd.crosstab(
    train["G3"].eq(0).map({True: "final grade 0", False: "final grade above 0"}),
    train["absences"].eq(0).map({True: "0 absences", False: "1 or more absences"}),
)

# %%
numeric_columns = ["age", "Dalc", "Walc", "G1", "G2"]
categorical_columns = ["school", "schoolsup"]
ordinal_columns = ["failures", "studytime"]


class GradeFeatureBuilder(BaseEstimator, TransformerMixin):
    """Combine the two alcohol scales and keep only the term grades known at that moment."""

    def __init__(self, drop_prior_grades=()):
        # The term grades the school does not have yet when it makes the prediction
        self.drop_prior_grades = drop_prior_grades

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        # Copy, so the caller's table is left unchanged
        X = X.copy()

        alcohol_cols = ["Dalc", "Walc"]
        X["alcohol_total"] = X[alcohol_cols].sum(axis=1)

        # Keep only the total, so alcohol use is not counted twice
        X = X.drop(alcohol_cols, axis=1)

        # A grade from a later term would leak the future into the model
        X = X.drop(list(self.drop_prior_grades), axis=1)

        return X

    def get_feature_names_out(self, input_features=None):
        return self.transform(pd.DataFrame(columns=input_features, dtype=float)).columns.to_numpy()


# The term grades not yet known at each moment
moments = {
    "at enrollment": ("G1", "G2"),
    "after term 1": ("G2",),
    "after term 2": (),
}
preprocessors = {
    moment: build_preprocessor(
        numeric_columns,
        categorical_columns,
        ordinal_columns,
        numeric_steps=(GradeFeatureBuilder(drop_prior_grades=grades),),
    )
    for moment, grades in moments.items()
}
for moment, preprocessor in preprocessors.items():
    print(f"{moment}:", list(preprocessor.fit(X_train).get_feature_names_out()))

# %% [markdown]
# ## Compare models
#
# Cross-validation splits the training set into parts called folds. Each fold takes a
# turn as practice test data while the model trains on the rest. You run each model as
# one pipeline (data preparation plus model). So the preparation steps are relearned
# inside every fold, and no fold sees its own test rows early.
#
# The score is RMSE (root mean squared error): the typical size of a miss, in grade
# points. Lower is better. The `DummyRegressor` always predicts the training average.
# It is the baseline: any useful model has to beat it.
#
# Each cell shows the average RMSE across folds. After the "±" comes its spread from
# fold to fold. If two models differ by less than that spread, you cannot tell them
# apart.
#
# The test section also reports two more scores. MAE (mean absolute error) is the
# average miss in grade points. R-squared compares squared errors with guessing the
# average grade of the rows being scored. A perfect fit scores 1. A negative score
# means the model does worse than that average.
#
# The four models, in one line each:
#
# * **Linear regression:** a weighted sum of the inputs.
# * **Lasso:** linear regression that shrinks weak weights to zero (regularization),
#   so it uses fewer inputs.
# * **SVR (support-vector regression):** fits a band around the data and ignores
#   misses smaller than the band.
# * **Gradient boosting:** many small decision trees, each one fixing the last one's
#   misses.
#
# Gradient boosting is held back (shallow trees, at least 20 students per leaf). Each
# fold trains on only about 200 students. Deep trees can memorize those and then do
# badly on new students. That is called overfitting.

# %%
cv_folds = settings.pick(2, 3)
models = {
    "Mean baseline": DummyRegressor(),
    "Linear regression": LinearRegression(),
    "SVR": SVR(),
    "Lasso": Lasso(),
    "Gradient boosting": HistGradientBoostingRegressor(
        max_depth=3,
        min_samples_leaf=20,
        learning_rate=0.05,
        max_iter=100,
        random_state=settings.SEED,
    ),
}

cv_results = {
    moment: compare_models(models, X_train, y_train, preprocessor, cv=cv_folds)
    for moment, preprocessor in preprocessors.items()
}
cv_summary = pd.DataFrame(
    {
        moment: result["mean"].map("{:.2f}".format) + " ± " + result["std"].map("{:.2f}".format)
        for moment, result in cv_results.items()
    }
).loc[cv_results["after term 2"]["mean"].sort_values().index]
cv_summary.columns = [f"CV RMSE, {moment}" for moment in cv_summary.columns]
cv_summary

# %% [markdown]
# The rule "copy the latest term grade" needs no training. So you can score it on all
# the training students and set it beside the cross-validation scores above.


# %%
def rmse(actual, predicted):
    return float(np.sqrt(np.mean((np.asarray(actual) - np.asarray(predicted)) ** 2)))


print(f"final = first-term grade, training students: RMSE {rmse(y_train, X_train['G1']):.2f}")
print(f"final = second-term grade, training students: RMSE {rmse(y_train, X_train['G2']):.2f}")

# %% [markdown]
# ## Tune the support-vector regressor
#
# The SVR has settings you choose before training, called hyperparameters. A grid
# search tries every combination and keeps the one with the best cross-validated score.
#
# This grid has 60 combinations. It tries both kernels (shapes of fit), three values of
# `C`, and five of `epsilon`. The RBF (radial basis function) kernel also gets three
# values of `gamma`. Each setting controls how closely the model follows the training data. You
# only need the best combination, not their meaning.
#
# The best score from a search is too hopeful. It is the best of many tries on the same
# folds. So use the comparison table above to judge which kind of model is
# better.

# %%
param_grid = settings.pick(
    [{"model__kernel": ["rbf"], "model__C": [1.0, 10.0], "model__epsilon": [0.5]}],
    [
        {"model__kernel": ["rbf"], "model__C": [1.0, 10.0, 100.0],
         "model__epsilon": [0.1, 0.5, 1.0, 2.0, 4.0], "model__gamma": ["scale", 0.01, 0.1]},
        {"model__kernel": ["linear"], "model__C": [1.0, 10.0, 100.0],
         "model__epsilon": [0.1, 0.5, 1.0, 2.0, 4.0]},
    ],
)  # fmt: skip
print(f"{len(ParameterGrid(param_grid))} candidates")

searches = {
    moment: tune(make_pipeline(preprocessor, SVR()), param_grid, X_train, y_train, cv=cv_folds)
    for moment, preprocessor in preprocessors.items()
}
for moment, search in searches.items():
    print(f"{moment:>13}: {search.best_params_}  CV RMSE {-search.best_score_:.3f}")

# %% [markdown]
# ## Evaluate on the held-out test set
#
# You score each tuned model once on the 79 held-out students. Plain linear regression
# tied with the SVR in cross-validation, so it is scored too. Scoring only once keeps
# the choice of model from being tuned to the test set. The two "final =" rows are the
# copy rules. They use no model at all.
#
# With so few students, test RMSE shifts a lot depending on who lands in the test set.
# So the second table adds a bootstrap interval. You redraw the test students at random
# 2,000 times, with repeats allowed. Each time, you recompute how much the SVR gains
# over a simpler rule. The middle 95% of those gains is the interval. An interval that
# crosses zero means the test cannot tell the two apart.

# %%
y_pred = {moment: search.best_estimator_.predict(X_test) for moment, search in searches.items()}
y_pred_linear = {
    moment: make_pipeline(preprocessor, LinearRegression()).fit(X_train, y_train).predict(X_test)
    for moment, preprocessor in preprocessors.items()
}
y_pred_baseline = np.full(len(y_test), y_train.mean())
y_copy = {"after term 1": X_test["G1"].to_numpy(), "after term 2": X_test["G2"].to_numpy()}

test_results = pd.DataFrame(
    {
        **{
            f"Tuned SVR, {moment}": regression_report(y_test, predicted)
            for moment, predicted in y_pred.items()
        },
        **{
            f"Linear, {moment}": regression_report(y_test, predicted)
            for moment, predicted in y_pred_linear.items()
        },
        "final = first-term grade": regression_report(y_test, y_copy["after term 1"]),
        "final = second-term grade": regression_report(y_test, y_copy["after term 2"]),
        "Mean baseline": regression_report(y_test, y_pred_baseline),
    }
).T
test_results

# %%
rng = np.random.default_rng(settings.SEED)
y_true = y_test.to_numpy()
resamples = [rng.integers(0, len(y_true), len(y_true)) for _ in range(2000)]
comparisons = {
    "SVR vs mean, at enrollment": ("at enrollment", y_pred_baseline),
    "SVR vs mean, after term 1": ("after term 1", y_pred_baseline),
    "SVR vs mean, after term 2": ("after term 2", y_pred_baseline),
    "SVR vs final = first-term grade": ("after term 1", y_copy["after term 1"]),
    "SVR vs final = second-term grade": ("after term 2", y_copy["after term 2"]),
}
gain_rows = {}
for name, (moment, simple_pred) in comparisons.items():
    svr_pred = y_pred[moment]
    gains = [
        rmse(y_true[rows], simple_pred[rows]) - rmse(y_true[rows], svr_pred[rows])
        for rows in resamples
    ]
    low, high = np.percentile(gains, [2.5, 97.5])
    gain_rows[name] = {
        "RMSE gain of the SVR": rmse(y_true, simple_pred) - rmse(y_true, svr_pred),
        "95% interval, low": low,
        "95% interval, high": high,
    }
pd.DataFrame(gain_rows).T

# %% [markdown]
# ### Who would be flagged?
#
# Flag a student when the predicted final grade is below 10, the pass mark. The cut-off
# is the school's rule, set in advance, not tuned on these students. The last two rows
# need no model: they flag a student whose latest term grade is under 10. Two scores:
#
# * **recall:** the share of students who went on to fail that the model flagged.
#   Low recall means struggling students slip through.
# * **precision:** the share of flagged students who did go on to fail. Low precision
#   means staff time goes to students who would have passed.
#
# The residual plots after the table show actual minus predicted grade for each test
# student. A residual far from zero is a big miss.

# %%
will_fail = y_true < 10
flag_rows = {}
all_preds = {
    "Mean baseline": y_pred_baseline,
    **{f"SVR, {moment}": predicted for moment, predicted in y_pred.items()},
    **{f"Linear, {moment}": predicted for moment, predicted in y_pred_linear.items()},
    "flag if first-term grade is under 10": y_copy["after term 1"],
    "flag if second-term grade is under 10": y_copy["after term 2"],
}
for name, predicted in all_preds.items():
    flagged = predicted < 10
    caught = int((flagged & will_fail).sum())
    flag_rows[name] = {
        "students who failed": int(will_fail.sum()),
        "flagged": int(flagged.sum()),
        "failed and flagged": caught,
        "recall": caught / will_fail.sum(),
        "precision": caught / flagged.sum() if flagged.sum() else 0.0,
    }
pd.DataFrame(flag_rows).T

# %%
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
for ax, (moment, predicted) in zip(axes, y_pred.items(), strict=True):
    residual_plot(y_test, predicted, title=f"Residuals: {moment}", ax=ax)
plt.tight_layout()
plt.show()

# %%
# Check how much the largest errors affect the score. The file gives no reason for a zero.
zero_final = y_test == 0
print(f"test students with a final grade of 0: {zero_final.sum()}")
print(
    "RMSE after term 2, excluding them:",
    round(regression_report(y_test[~zero_final], y_pred["after term 2"][~zero_final])["RMSE"], 3),
)

# %% [markdown]
# ## What does a tree model look at after the first term?
#
# The main models here are the SVR and linear regression. Gradient boosting is
# the tree model in the comparison. After term 1 it ties with linear regression in
# cross-validation, and SHAP can open it up. So this section explains
# gradient boosting after term 1, the moment a school can still act. It tells you
# which inputs this kind of model leans on. It does not explain the SVR's predictions.
#
# * **SHAP** splits each prediction into a contribution from each input, in grade
#   points. The average prediction plus the contributions add up to the prediction.
# * **LIME** fits a small
#   straight-line model on made-up rows drawn from the training data, weighted toward
#   rows like this one. It is random, so you run it with five seeds and check that
#   they agree. A seed fixes the random draws so a run repeats.
#
# The model is refitted on the training set with only the columns known after term 1.
# SHAP then explains the raw columns, so `school` stays one input instead of two
# encoded ones. Every explanation uses the 79 held-out test students.

# %%
term1_numeric = [column for column in numeric_columns if column != "G2"]
explain_columns = term1_numeric + categorical_columns + ordinal_columns
tree_model = make_pipeline(
    build_preprocessor(term1_numeric, categorical_columns, ordinal_columns,
                       numeric_steps=(GradeFeatureBuilder(),)),
    clone(models["Gradient boosting"]),
).fit(X_train[explain_columns], y_train)  # fmt: skip
X_explain = X_test[explain_columns]
print(
    "CV RMSE after term 1:",
    cv_summary.loc[["Gradient boosting", "Linear regression"], "CV RMSE, after term 1"].to_dict(),
)
print(
    f"gradient boosting test RMSE after term 1: {rmse(y_true, tree_model.predict(X_explain)):.2f}"
)

shap_result = shap_values_for(tree_model, X_explain, background=X_train[explain_columns])
print(f"base value (average prediction): {shap_result.base_value:.2f} grade points")
print(f"additivity check, largest gap: {additivity_gap(shap_result):.1e} (about 0 is good)")

# %% [markdown]
# ### Which inputs matter most, by two methods
#
# SHAP's ranking is the mean size of each input's contribution. Permutation importance
# shuffles one input among the test students and measures how much RMSE grows. Each
# shuffle is random, so `rmse_rise_sd` gives the spread of the rise from shuffle to
# shuffle. Do not rank inputs whose rises differ by less than that spread. Where the
# two methods disagree, trust neither alone.

# %%
shap_rank = shap_importance(shap_result)
permutation = permutation_importance(tree_model, X_explain, y_test, scoring="neg_root_mean_squared_error",
                              n_repeats=settings.pick(3, 20), random_state=settings.SEED)  # fmt: skip
perm_rank = pd.DataFrame(
    {"feature": explain_columns, "rmse_rise": permutation.importances_mean,
     "rmse_rise_sd": permutation.importances_std}
).sort_values("rmse_rise", ascending=False, ignore_index=True)  # fmt: skip
ranks = shap_rank.assign(shap_rank=shap_rank.index + 1).merge(
    perm_rank.assign(perm_rank=perm_rank.index + 1), on="feature"
)
display(ranks.set_index("feature").round(3))
print(f"top 3 inputs shared by SHAP and permutation: {top_inputs_agree(shap_rank, perm_rank):.2f}")


def push_plot(table, value, label, title, ax):
    """Horizontal bars pushing right (up) or left (down) from zero."""
    table = table.iloc[::-1]
    colors = np.where(table[value] > 0, "tab:red", "tab:blue")
    ax.barh(table[label].astype(str), table[value], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontweight="bold")


fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
push_plot(shap_rank, "mean_abs_shap", "feature", "SHAP: mean size of contribution", axes[0])
push_plot(perm_rank, "rmse_rise", "feature", "Permutation: RMSE rise (test)", axes[1])
axes[0].set_xlabel("grade points")
axes[1].set_xlabel("grade points")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### How the first-term grade moves the prediction
#
# Each dot is one test student: the first-term grade against its contribution to the
# predicted final grade. Above the line it pushes the prediction up, below it down.

# %%
top_feature = shap_rank["feature"].iloc[0]
dependence = dependence_table(shap_result, top_feature)
fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(dependence[top_feature], dependence["contribution"], alpha=0.6, color="tab:blue")
ax.axhline(0, color="black", linewidth=0.8)
ax.set_xlabel(top_feature)
ax.set_ylabel("contribution (grade points)")
ax.set_title(f"SHAP dependence: {top_feature}", fontweight="bold")
plt.tight_layout()
plt.show()
print(dependence.groupby(top_feature)["contribution"].mean().round(2).to_dict())

# %% [markdown]
# ### One student near the pass mark
#
# The test student whose predicted grade is closest to 10. SHAP and LIME explain the
# same prediction, both in grade points. SHAP measures each input against the average
# prediction. LIME compares rows inside the input's range (`rule`) with rows outside
# it. So sizes can differ.
# Red bars push the prediction up, blue bars push it down.
#
# LIME is random. The spread table reruns it with five seeds and shows each weight's
# mean, lowest, and highest value. `same_sign` is the share of runs that agree with the
# mean's sign. A range that crosses zero is noise. The last line flips `school` for
# every test student and checks whether any prediction moves.

# %%
predictions = pd.Series(shap_result.model_output)
student = int((predictions - 10).abs().idxmin())
lime_samples = settings.pick(300, 5000)


def lime_for(seed):
    return lime_tabular_row(tree_model, X_train[explain_columns], X_explain.iloc[student],
                            num_samples=lime_samples, seed=seed)  # fmt: skip


shap_table = shap_row(shap_result, student)
lime_table = lime_for(0)
stability = lime_stability(lime_for, seeds=range(5))
print(f"predicted final grade {predictions[student]:.2f}, actual {y_true[student]}")
print(f"top 3 inputs shared by SHAP and LIME: {top_inputs_agree(shap_table, lime_table):.2f}")
print(f"LIME top-3 agreement across 5 seeds (names only): {stability['agreement'].mean():.2f}")
side_by_side = shap_table.merge(lime_table, on="feature", how="left")
display(side_by_side.rename(columns={"contribution": "shap", "weight": "lime"}).round(2))
display(lime_weight_spread(lime_for, seeds=range(5)).round(2))
school_flipped = X_explain.assign(school=X_explain["school"].map({"GP": "MS", "MS": "GP"}))
school_change = np.abs(tree_model.predict(school_flipped) - tree_model.predict(X_explain)).max()
print(f"largest prediction change when school is flipped: {school_change:.2f} grade points")

fig, axes = plt.subplots(1, 2, figsize=(13, 4))
push_plot(shap_table, "contribution", "feature", "SHAP (grade points)", axes[0])
push_plot(lime_table, "weight", "rule", "LIME", axes[1])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **At enrollment the models know little, and this is where they matter.** The tuned
#   SVR misses by **4.21 points** on the 0-20 scale (test RMSE), against 4.55 for always
#   guessing the training average. On 79 test students that gain (0.35 points) could be
#   chance: its 95% bootstrap interval runs from -0.01 to 0.74, which includes no gain.
#   Cross-validation shows a small gain too (untuned SVR 4.28 ± 0.04 against 4.59 for the
#   average).
# * **A flag at enrollment misses about half the students who go on to fail.** The SVR's
#   enrollment flag catches 13 of the 27 students who failed (recall 0.481), with
#   precision 0.619. So it finds about half of them, and about 6 in 10 flagged students
#   did fail. No term grade exists yet, so there is no copy rule to fall back on.
# * **Once a term grade is known, the models add nothing measurable.** Copying the
#   second-term grade misses by **2.07 points** on the test students, against 2.13 for
#   the tuned SVR and 2.15 for linear regression. After term 1, copying `G1` misses by
#   2.40, against 2.55 and 2.63. Both SVR gains over the copy rule have 95% intervals
#   that cross zero, so neither comparison establishes a gain.
# * **On the training students, the copy rules are level with linear regression.** The
#   copy rules score 1.99 (after term 2) and 2.90 (after term 1), against 1.88 ± 0.11
#   and 2.77 ± 0.34 for cross-validated linear regression. Each gap is no bigger than
#   the fold-to-fold spread, so you cannot tell them apart.
# * **A school can use the latest term grade as it is.** The flag "second-term grade
#   under 10" catches 26 of the 27 who failed with 32 flags (precision 0.81). So 81% of
#   flagged students did fail. The SVR catches all 27, but with 36 flags (precision
#   0.75).
# * **Five students with a final grade of 0 account for much of the error.**
#   Leaving them out would lower the after-term-2 RMSE of the SVR from 2.13 to 1.14.
#   Keep all students in the main score. The data cannot tell us who missed the exam.
# * **The absence count is left out because it leaks the outcome.** All 33 training
#   students with a final grade of 0 have 0 recorded absences. The count covers the
#   whole year, so it would let the models see end-of-year information.
# * **A tree model leans almost entirely on the first-term grade.** In gradient boosting
#   after term 1 (test RMSE 2.70; cross-validation 2.75 against 2.77 for linear
#   regression), SHAP gives `G1` 68% of all credit. On average `G1` moves a prediction
#   by 3.23 grade points, and past failures come second (0.45). Permutation importance
#   agrees on `G1`: shuffling it raises test RMSE by 3.15 points, with a spread of 0.34
#   from shuffle to shuffle. No other rise stands clear of its spread.
# * **The other inputs barely matter to the tree model.** Shuffling any input other than
#   `G1` raises test RMSE by at most 0.07 points, and each of those rises has a spread
#   of 0.02 to 0.07. So they are too close to rank. Flipping `school` changes no
#   prediction (0.00 points), so any `school` weight from LIME is sampling noise.
# * **For one student, SHAP and LIME agree on the top three inputs, not on sizes.** The model
#   predicts 9.82, slightly under the pass mark, and the final grade was 6. A `G1` of 8
#   pulls the prediction down (SHAP -1.95, LIME -6.63), and school support pushes it up
#   (1.22 and 0.92). Age comes third in both, but LIME gives it 0.82 (0.73 to 0.90 across
#   seeds) and SHAP only 0.28.
# * **This explains the model, not the world.** A contribution is not a cause: the model
#   adds points for school support, but that does not mean support raises grades. In the
#   exploration plots, past class failures are the clearest signal outside grades. These
#   are patterns in one sample, so do not single out students on them alone.
#
# ## Reuse
#
# * Template: `templates/03-regression/tabular_regression.py`
# * Functions: `dskit.tabular.pipelines.build_preprocessor`,
#   `dskit.tabular.model_selection.compare_models` and `tune`,
#   `dskit.tabular.metrics.regression_report`, `dskit.eda.plots.target_vs_feature_grid`,
#   `correlation_heatmap`, `residual_plot`, and `dskit.explain` (SHAP, LIME, and their checks).
