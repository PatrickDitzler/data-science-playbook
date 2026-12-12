# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Who earns over 50K, and where should the line be drawn?
#
# A classifier gives you a probability. You still need a rule that turns it into a
# yes or no. That cut-off is the [threshold](../../../docs/glossary.md#scores-for-predicting-categories), and most code quietly uses 0.5.
# But 0.5 is rarely the line that fits your decision, so it pays to pick it on purpose.
#
# This notebook predicts whether a person earns over 50K a year from census data. It
# treats the threshold as a choice you make on purpose. It rebuilds the usual scores
# from scratch and checks each one against scikit-learn. It then tries every threshold.
# Last, it compares the default with a chosen threshold on data the model never saw.
#
# **Data:** UCI Adult (Census Income), taken from the 1994 US Census by Becker and
# Kohavi, via OpenML; licensed CC BY 4.0. It holds 48,842 adults, about a quarter of
# them above 50K. Every share and score below describes this unweighted 1994 sample.
# 50K is in 1994 dollars. None of it describes today's workers.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import confusion_heatmap
from dskit.eda.summaries import missing_table
from dskit.tabular.metrics import (
    accuracy,
    apply_threshold,
    auc_from_points,
    classification_summary,
    confusion_array,
    confusion_counts,
    f_score,
    precision_and_recall,
    roc_points,
    to_binary,
)
from dskit.tabular.model_selection import compare_models
from dskit.tabular.thresholds import (
    best_threshold,
    precision_recall_plot,
    ranking_scores,
    roc_plot,
    sweep_plot,
    threshold_for_recall,
    threshold_table,
)

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load and split
#
# Set the test set aside first. Make every choice below on the training set alone,
# including the threshold. At the end, check for matching records across the split
# before interpreting the test scores.

# %%
adults = load_dataset("adult_income")

# Text columns may arrive as pandas' "string" type. Its missing marker (NA) breaks
# scikit-learn's imputer. The plain str type marks missing as NaN, which works.
text_columns = adults.select_dtypes("string").columns
adults[text_columns] = adults[text_columns].astype("str")

# %%
X_train, X_test, y_train, y_test = train_test_split(
    adults.drop(columns="class"), adults["class"], test_size=0.20, random_state=settings.SEED
)
train = X_train.join(y_train)
print(f"train: {len(X_train):,} people, test: {len(X_test):,} people")

# %%
train.info()

# %% [markdown]
# ## Explore the training set
#
# The two classes are uneven, and that matters later. This is called
# [class imbalance](../../../docs/glossary.md#data-and-set-up). A model that always says "50K or less" is
# already right about three times in four.

# %%
y_train.value_counts(normalize=True).rename("share").to_frame()

# %%
# Missing values sit in only three text columns
missing_table(X_train)

# %%
# fnlwgt is left out. It is the census sampling weight (how many people a record stands
# for). It describes the survey design, not the person.
number_cols = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
text_cols = ["workclass", "education", "marital_status", "occupation", "relationship",
                  "race", "sex", "native_country"]  # fmt: skip

train[number_cols].describe()

# %%
train[number_cols].hist(bins=30, figsize=(12, 7))
plt.tight_layout()
plt.show()

# %%
# Share of high earners across a few attributes
high_earner = (y_train == ">50K").rename("share above 50K")
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))

high_earner.groupby(X_train["education_num"]).mean().plot.bar(ax=axes[0], color="tab:blue")
axes[0].set_title("By years of education", fontweight="bold")

by_marital = high_earner.groupby(X_train["marital_status"]).mean().sort_values()
by_marital.plot.barh(ax=axes[1], color="tab:orange")
axes[1].set_title("By marital status", fontweight="bold")

hours_band = pd.cut(X_train["hours_per_week"], [0, 20, 35, 40, 50, 99],
                    labels=["<=20", "21-35", "36-40", "41-50", ">50"])  # fmt: skip
high_earner.groupby(hours_band, observed=True).mean().plot.bar(ax=axes[2], color="tab:green")
axes[2].set_title("By hours worked per week", fontweight="bold")

for ax in axes:
    ax.set_ylabel("share above 50K" if ax is not axes[1] else "")
plt.tight_layout()
plt.show()

# %%
# Capital gains and losses are zero for most people but huge for a few
capital = X_train[["capital_gain", "capital_loss"]]
pd.DataFrame(
    {
        "share non-zero": (capital > 0).mean(),
        "share above 50K when non-zero": [
            high_earner[X_train[column] > 0].mean() for column in capital.columns
        ],
    }
)

# %% [markdown]
# ## Prepare features
#
# A custom step shows how to add a feature of your own. It replaces capital gains and
# capital losses with one net figure, `capital_net = capital_gain - capital_loss`.
#
# Netting looks natural, but it has a cost here. In the table above, people with a
# capital loss are high earners about twice as often as people in general. So a loss
# marks a wealthier person, as a gain does. A net figure makes a straight-line model
# treat a loss as the opposite of a gain. The model comparison below measures what that
# costs.
#
# A plain function does this. The imputer hands it a table with column names, so it
# picks the two columns by name.
#
# The other steps are standard:
#
# * Imputation fills in missing values: the column mean for numbers, the most common
#   value for text.
# * Standard scaling puts every number column on the same scale (mean 0, spread 1).
# * [One-hot encoding](../../../docs/glossary.md#fitting) turns each text category into its own 0/1 column.


# %%
def net_capital(table):
    netted = table.drop(columns=["capital_gain", "capital_loss"])
    netted["capital_net"] = table["capital_gain"] - table["capital_loss"]
    return netted


preprocessing = ColumnTransformer(
    [
        ("numbers", make_pipeline(
            SimpleImputer(strategy="mean").set_output(transform="pandas"),
            FunctionTransformer(net_capital),
            StandardScaler(),
        ), number_cols),
        ("text", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), text_cols),
    ]
)  # fmt: skip

print("prepared training matrix:", preprocessing.fit_transform(X_train).shape)

# %% [markdown]
# ## Compare models
#
# You test four classifiers and a baseline that always guesses the most common class.
# A [baseline](../../../docs/glossary.md#splitting-and-validation) is the simplest guess, the score any real
# model has to beat. The SGD
# classifier is a linear model trained by stochastic gradient descent, a fast
# step-by-step fitting method.
#
# Each model is scored with [cross-validation](../../../docs/glossary.md#splitting-and-validation). That
# means the training set is split into
# folds, and each fold takes a turn as the check set. Each fit learns its preprocessing
# from the other folds and keeps the check rows aside.
#
# [Accuracy](../../../docs/glossary.md#scores-for-predicting-categories), the share of right answers, is shown because people look at it
# first. [ROC AUC](../../../docs/glossary.md#scores-for-predicting-categories) is shown because it scores how well the model ranks people by
# probability. It is
# the chance that a random high earner gets a higher score than a random other person
# (0.5 is guessing, 1 is perfect). Choosing a threshold depends on that ranking.

# %%
cv_folds = settings.pick(2, 3)
models = {
    "Majority class": DummyClassifier(),
    "Logistic regression": LogisticRegression(random_state=settings.SEED, max_iter=1000),
    "SGD classifier": SGDClassifier(random_state=settings.SEED),
    # Leaves of at least 20 people stop the forest memorizing the training rows
    "Random forest": RandomForestClassifier(
        n_estimators=settings.pick(50, 100),
        min_samples_leaf=20,
        random_state=settings.SEED,
        n_jobs=4,
    ),
    "Gradient boosting": HistGradientBoostingClassifier(random_state=settings.SEED),
}

cv_accuracy = compare_models(models, X_train, y_train, preprocessing, cv=cv_folds,
                             scoring="accuracy")  # fmt: skip
cv_auc = compare_models(models, X_train, y_train, preprocessing, cv=cv_folds, scoring="roc_auc")

# The std (standard deviation) column shows how much scores vary between folds.
# As a rule of thumb, a gap under about two std is too small to call a difference.
pd.DataFrame(
    {
        "CV accuracy": cv_accuracy["mean"],
        "accuracy std": cv_accuracy["std"],
        "CV ROC AUC": cv_auc["mean"],
        "ROC AUC std": cv_auc["std"],
    }
).sort_values("CV ROC AUC", ascending=False)

# %% [markdown]
# ### What netting costs
#
# The same logistic regression, with capital gain and capital loss kept as two columns,
# is cross-validated on the same folds.

# %%
preprocessing_apart = ColumnTransformer(
    [
        ("numbers", make_pipeline(SimpleImputer(strategy="mean"), StandardScaler()), number_cols),
        ("text", make_pipeline(
            SimpleImputer(strategy="most_frequent"),
            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
        ), text_cols),
    ]
)  # fmt: skip
apart_name = "Logistic regression, gain and loss kept apart"
apart_models = {apart_name: LogisticRegression(random_state=settings.SEED, max_iter=1000)}
cv_auc_apart = compare_models(apart_models, X_train, y_train, preprocessing_apart, cv=cv_folds,
                              scoring="roc_auc")  # fmt: skip
netting = pd.concat(
    [
        cv_auc.loc[["Logistic regression"]].rename(
            index={"Logistic regression": "Logistic regression, netted"}
        ),
        cv_auc_apart,
    ]
)
netting_cost = cv_auc_apart.loc[apart_name, "mean"] - cv_auc.loc["Logistic regression", "mean"]
print(f"ROC AUC lost by netting: {netting_cost:.4f}")
netting

# %% [markdown]
# Kept apart, the logistic regression scores about 0.904, against 0.898 netted. Netting
# costs about 0.006 ROC AUC, a gap of about two fold standard deviations, because
# people with losses also tend to earn more. The rest of the notebook keeps the netted
# pipeline as its example of a custom step, so its logistic numbers sit a little below
# what the model could reach. The order of the models does not change.
#
# From here on you use the logistic regression, because each coefficient shows how one
# input moves the prediction. Gradient boosting stays alongside as the strongest rival.
#
# `cross_val_predict` gives every training row a prediction from a model that never saw
# that row. These [out-of-fold](../../../docs/glossary.md#splitting-and-validation) predictions act as a
# validation set for choosing the threshold.

# %%
logistic_pipeline = make_pipeline(
    preprocessing, LogisticRegression(random_state=settings.SEED, max_iter=1000)
)
boosting_pipeline = make_pipeline(
    preprocessing, HistGradientBoostingClassifier(random_state=settings.SEED)
)

oof_labels = cross_val_predict(logistic_pipeline, X_train, y_train, cv=cv_folds)

precision = round(precision_score(y_train, oof_labels, pos_label=">50K"), 2)
recall = round(recall_score(y_train, oof_labels, pos_label=">50K"), 2)
f1 = round(f1_score(y_train, oof_labels, pos_label=">50K"), 2)
print(f"logistic regression at the default threshold: precision {precision}, "
      f"recall {recall}, F1 {f1}")  # fmt: skip

# %%
# Column 1 is ">50K", because the classes are sorted alphabetically
logistic_train_proba = cross_val_predict(
    logistic_pipeline, X_train, y_train, cv=cv_folds, method="predict_proba"
)[:, 1]
boosting_train_proba = cross_val_predict(
    boosting_pipeline, X_train, y_train, cv=cv_folds, method="predict_proba"
)[:, 1]

# %% [markdown]
# ## The metrics, from scratch
#
# The functions in `dskit.tabular.metrics` build each score from four counts:
#
# * true positive: a high earner, flagged;
# * false positive: not a high earner, but flagged;
# * true negative: not a high earner, not flagged;
# * false negative: a high earner, missed.
#
# The four counts together form the [confusion matrix](../../../docs/glossary.md#scores-for-predicting-categories), a table of right and wrong
# answers by class. Then take ratios:
#
# * [Precision](../../../docs/glossary.md#scores-for-predicting-categories) is the share of flagged people who really earn over 50K.
# * [Recall](../../../docs/glossary.md#scores-for-predicting-categories) (also called sensitivity, or TPR, true positive rate) is the share of
#   high earners the model finds. The test table below labels it "sensitivity".
# * FPR, the false positive rate, is the share of others wrongly flagged.
# * [F1](../../../docs/glossary.md#scores-for-predicting-categories) blends precision and recall into one score (their harmonic mean). It is
#   high only when both are high. F2 leans toward recall, F0.5 toward precision.
#
# If a ratio would divide by zero, it returns 0 instead of an error. This happens, for
# example, with precision when nothing is flagged. The table checks every function
# against scikit-learn on the out-of-fold predictions.

# %%
y_oof = to_binary(y_train, ">50K")
flags = apply_threshold(logistic_train_proba, 0.5)

counts = confusion_counts(y_oof, flags)
precision, recall = precision_and_recall(y_oof, flags)
(fpr_at_half,), _ = roc_points(y_oof, logistic_train_proba, [0.5])
sk_fp_rate = counts["fp"] / (counts["fp"] + counts["tn"])

checks = pd.DataFrame(
    [
        ("accuracy", accuracy(y_oof, flags), accuracy_score(y_oof, flags)),
        ("precision", precision, precision_score(y_oof, flags)),
        ("recall (TPR)", recall, recall_score(y_oof, flags)),
        ("F1", f_score(y_oof, flags), f1_score(y_oof, flags)),
        ("F2", f_score(y_oof, flags, 2), fbeta_score(y_oof, flags, beta=2)),
        ("F0.5", f_score(y_oof, flags, 0.5), fbeta_score(y_oof, flags, beta=0.5)),
        ("FPR", fpr_at_half, sk_fp_rate),
    ],
    columns=["metric", "from scratch", "scikit-learn"],
).set_index("metric")
checks["match"] = np.isclose(checks["from scratch"], checks["scikit-learn"])
checks

# %%
print("confusion counts at 0.5:", counts)

# %% [markdown]
# ### ROC curve over thresholds
#
# The ROC (receiver operating characteristic) curve plots FPR against TPR as the
# threshold moves from 1 down to 0. AUC is the area under it. The from-scratch version
# checks a fixed grid of 101 thresholds. scikit-learn checks every distinct probability.
# On the real data the two curves match. The area under the grid curve is within
# rounding of the exact AUC.

# %%
grid_fpr, grid_tpr = roc_points(y_oof, logistic_train_proba, np.linspace(0, 1, 101))
fpr_sk, tpr_sk, thresholds_sk = roc_curve(y_oof, logistic_train_proba)

ax = roc_plot(
    {"scikit-learn (every threshold)": (fpr_sk, tpr_sk)},
    title="ROC curve, logistic regression (out-of-fold)",
)
ax.scatter(grid_fpr, grid_tpr, s=12, color="black", zorder=3, label="from scratch (101 thresholds)")
ax.legend(loc="lower right")
plt.show()

# Given the same thresholds, the from-scratch function matches scikit-learn exactly
same_fpr, same_tpr = roc_points(y_oof, logistic_train_proba, thresholds_sk)
print(
    "largest TPR/FPR difference at scikit-learn's thresholds:",
    max(np.abs(np.subtract(same_tpr, tpr_sk)).max(), np.abs(np.subtract(same_fpr, fpr_sk)).max()),
)
print(f"AUC from the 101-point grid: {auc_from_points(grid_fpr, grid_tpr):.4f}")
print(f"AUC, scikit-learn:           {roc_auc_score(y_oof, logistic_train_proba):.4f}")  # fmt: skip

# %% [markdown]
# ### Both models, ROC and precision-recall
#
# When one class is rare, the precision-recall curve tells you more. It plots precision
# against recall as the threshold moves. A constant score gives average precision
# equal to the share of positives (about 0.24). A poor ranking can score lower.
# [Average precision](../../../docs/glossary.md#scores-for-predicting-categories) (PR-AUC) sums up that curve in one number:
# higher is better.

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5.5))
curves = {"Logistic regression": logistic_train_proba, "Gradient boosting": boosting_train_proba}
roc_plot(curves, y_true=y_oof, title="ROC (out-of-fold)", ax=axes[0])
precision_recall_plot(curves, y_true=y_oof, title="Precision-recall (out-of-fold)",
                      ax=axes[1])  # fmt: skip
plt.tight_layout()
plt.show()

oof_ranking = pd.DataFrame(
    {
        "Constant score": ranking_scores(y_oof, np.zeros_like(y_oof)),
        **{name: ranking_scores(y_oof, proba) for name, proba in curves.items()},
    }
).T
for name, row in oof_ranking.iterrows():
    print(f"{name}, out-of-fold: ROC AUC {row['roc_auc']:.3f}, "
          f"average precision {row['average_precision']:.3f}")  # fmt: skip
oof_ranking

# %% [markdown]
# ## Choose the threshold
#
# The sweep below scores every threshold from 0.05 to 0.95 on the out-of-fold
# probabilities. Two rules are compared:
#
# * **best F1.** Balance precision and recall. F1 ignores correct negative calls.
#   It does not measure the cost of mistakes.
# * **recall of at least 0.80.** Use this when missing a high earner is the costly
#   error. An example is a campaign that should reach most of them. Take the highest
#   threshold that meets the target. It flags the fewest people among the qualifying choices.

# %%
sweep = threshold_table(y_oof, logistic_train_proba)
sweep.set_index("threshold")[["precision", "recall", "f1", "fpr", "accuracy",
                              "predicted_positive_rate"]].round(3)  # fmt: skip

# %%
best_f1 = best_threshold(sweep, "f1")
recall_80 = threshold_for_recall(sweep, 0.80)
chosen_thresholds = {
    "default 0.5": 0.5,
    "best F1": float(best_f1["threshold"]),
    "recall >= 0.80": float(recall_80["threshold"]),
}
print("logistic regression:", chosen_thresholds)

# The F1 curve is flat near its peak. Any threshold within 0.005 of the best F1 is
# about as good. Pick inside that range by the cost of each error.
near_best = sweep.loc[sweep["f1"] >= best_f1["f1"] - 0.005, "threshold"]
print(f"thresholds within 0.005 of the best F1: {near_best.min():.2f} to {near_best.max():.2f}")

sweep_plot(sweep, metrics=("precision", "recall", "f1", "accuracy"),
           marker=chosen_thresholds["best F1"],
           title="Logistic regression: metrics by threshold (out-of-fold)")  # fmt: skip
plt.show()

# %%
# The same two rules, applied to gradient boosting's own out-of-fold probabilities
boosting_sweep = threshold_table(y_oof, boosting_train_proba)
boosting_thresholds = {
    "default 0.5": 0.5,
    "best F1": float(best_threshold(boosting_sweep, "f1")["threshold"]),
    "recall >= 0.80": float(threshold_for_recall(boosting_sweep, 0.80)["threshold"]),
}
print("gradient boosting:", boosting_thresholds)

# %% [markdown]
# ## Evaluate on the held-out test set
#
# Both pipelines are refitted on the full training set. Each model keeps the thresholds it
# got above from its own out-of-fold probabilities. They are applied unchanged to its test
# probabilities.
#
# Every choice is already made: the models, their ranking, and the thresholds all come
# from the training rows. The test set is a check of those choices, scored once.

# %%
logistic_pipeline.fit(X_train, y_train)
boosting_pipeline.fit(X_train, y_train)

test_labels = to_binary(y_test, ">50K")
always_no = np.zeros_like(test_labels)
test_records = X_test.join(y_test)
matches = test_records.merge(train.drop_duplicates(), how="inner")
print(f"Test rows: {len(test_records):,}. Exact matches in training: {len(matches):,}.")
print(f"High earners in the test set: {test_labels.sum():,}")
print(f"High earners among matching rows: {(matches['class'] == '>50K').sum():,}")
logistic_test_proba = logistic_pipeline.predict_proba(X_test)[:, 1]
boosting_test_proba = boosting_pipeline.predict_proba(X_test)[:, 1]

test_results = pd.DataFrame(
    {
        f"{model}, {rule} (t = {threshold:.2f})": classification_summary(
            test_labels, apply_threshold(proba, threshold)
        )
        for model, proba, rules in [
            ("Logistic", logistic_test_proba, chosen_thresholds),
            ("Gradient boosting", boosting_test_proba, boosting_thresholds),
        ]
        for rule, threshold in rules.items()
    }
).T
pd.concat(
    [
        pd.DataFrame(
            [classification_summary(test_labels, always_no)], index=["Always 50K or less"]
        ),
        test_results,
    ]
)

# %%
pd.DataFrame(
    {
        "Constant score": ranking_scores(test_labels, always_no),
        "Logistic regression": ranking_scores(test_labels, logistic_test_proba),
        "Gradient boosting": ranking_scores(test_labels, boosting_test_proba),
    }
).T

# %%
fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (rule, threshold) in zip(axes, chosen_thresholds.items(), strict=True):
    test_flags = apply_threshold(logistic_test_proba, threshold)
    confusion_heatmap(confusion_array(test_labels, test_flags), labels=["<=50K", ">50K"],
                      title=f"Logistic, {rule} (t = {threshold:.2f})", ax=ax)  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Why did the model say that? SHAP and LIME
#
# The logistic regression is the model you chose above. This section asks which inputs
# move its probability of ">50K", overall and for single people. Every row explained here
# comes from the test set.
#
# * **[SHAP](../../../docs/glossary.md#fitting)** splits one prediction into a contribution
#   from each input. The contributions add up to the prediction, starting from a base
#   value. The base value is the average prediction over 100 training people drawn at
#   random, so it moves with that draw.
# * **[LIME](../../../docs/glossary.md#fitting)** fits a small
#   straight-line model around one prediction and reports its weights. It is random,
#   so you run it with several seeds and check that it agrees.
#
# Both work on the raw columns. So `capital_gain` and `capital_loss` get separate credit,
# though the model only sees their difference.

# %%
from IPython.display import display
from sklearn.inspection import permutation_importance

from dskit._progress import plain_progress_bars

plain_progress_bars()  # SHAP imports tqdm.auto, which warns in Jupyter without widgets
from dskit.explain import (
    additivity_gap,
    lime_stability,
    lime_tabular_row,
    shap_importance,
    shap_row,
    shap_values_for,
    top_inputs_agree,
)


def push_plot(table, value, label, title, ax):
    """Horizontal bars pushing right (toward >50K) or left (away) from zero."""
    table = table.iloc[::-1]
    colors = np.where(table[value] > 0, "tab:red", "tab:blue")
    ax.barh(table[label].astype(str), table[value], color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(title, fontweight="bold")


explain_columns = number_cols + text_cols
explain_X = X_test[explain_columns].sample(n=settings.pick(40, 200), random_state=settings.SEED)
# One permutation per row keeps this to seconds. Seed 0 also picks the 100 background people.
shap_result = shap_values_for(
    logistic_pipeline, explain_X, background=X_train[explain_columns], seed=0
)
print(f"SHAP explains the {shap_result.output} of >50K for {len(explain_X)} test people.")
print(f"base value (average prediction over the seed-0 background): {shap_result.base_value:.3f}")
print(f"additivity check, largest gap: {additivity_gap(shap_result):.1e} (about 0 is right)")

# %% [markdown]
# ### Which inputs matter most, by two methods
#
# SHAP ranks inputs by the mean size of their contribution. Permutation importance
# shuffles one input across the test set and measures how much ROC AUC drops. The first
# asks how much an input moves the probability. The second asks how much ranking power
# is lost without it.
#
# One SHAP run is not enough here. A seed fixes a random draw so you can repeat it.
# Each seed draws a different background sample, and
# the ranking moves with it. So you run SHAP with five seeds and keep the spread.
# Permutation importance repeats each shuffle, and its standard deviation is shown too.

# %%
shap_seeds = range(5)
runs = {0: shap_result}
for seed in shap_seeds[1:]:
    runs[seed] = shap_values_for(
        logistic_pipeline, explain_X, background=X_train[explain_columns], seed=seed
    )
by_seed = pd.DataFrame(
    {
        seed: shap_importance(result).set_index("feature")["mean_abs_shap"]
        for seed, result in runs.items()
    }
)
seed_ranks = by_seed.rank(ascending=False).astype(int)
shap_rank = (
    pd.DataFrame(
        {
            "mean_abs_shap": by_seed.mean(axis=1),
            "shap_low": by_seed.min(axis=1),
            "shap_high": by_seed.max(axis=1),
        }
    )
    .assign(
        shap_ranks=seed_ranks.min(axis=1).astype(str) + "-" + seed_ranks.max(axis=1).astype(str)
    )
    .sort_values("mean_abs_shap", ascending=False)
    .rename_axis("feature")
    .reset_index()
)
shap_rank["shap_share"] = shap_rank["mean_abs_shap"] / shap_rank["mean_abs_shap"].sum()
bases = pd.Series({seed: result.base_value for seed, result in runs.items()})
print(f"base value over {len(runs)} seeds: {bases.min():.3f} to {bases.max():.3f}")

permutation = permutation_importance(logistic_pipeline, X_test[explain_columns], y_test,
                                     scoring="roc_auc", n_repeats=settings.pick(2, 5),
                                     random_state=settings.SEED)  # fmt: skip
perm_rank = pd.DataFrame(
    {
        "feature": explain_columns,
        "auc_drop": permutation.importances_mean,
        "auc_drop_std": permutation.importances_std,
    }
).sort_values("auc_drop", ascending=False, ignore_index=True)
perm_rank["perm_share"] = perm_rank["auc_drop"] / perm_rank["auc_drop"].sum()
ranks = shap_rank.assign(shap_rank=shap_rank.index + 1).merge(
    perm_rank.assign(perm_rank=perm_rank.index + 1), on="feature"
)
shared = [
    top_inputs_agree(
        by_seed[seed].sort_values(ascending=False).rename_axis("feature").reset_index(), perm_rank
    )
    for seed in runs
]
print(f"share of top 3 inputs that SHAP and permutation have in common, per seed: "
      f"{min(shared):.2f} to {max(shared):.2f}")  # fmt: skip

# education (text) and education_num (years) carry the same information
codes_per_level = X_train.groupby("education", observed=True)["education_num"].nunique().max()
education_credit = shap_rank.set_index("feature").loc[
    ["education", "education_num"], "mean_abs_shap"
]
print(f"education_num values per education level: at most {codes_per_level}")
print(f"education credit: education_num {education_credit['education_num']:.4f} + education "
      f"{education_credit['education']:.4f} = {education_credit.sum():.4f}")  # fmt: skip

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
push_plot(shap_rank, "mean_abs_shap", "feature", "SHAP: mean size of contribution (5 seeds)",
          axes[0])  # fmt: skip
push_plot(perm_rank, "auc_drop", "feature", "Permutation: ROC AUC drop (test)", axes[1])
plt.tight_layout()
plt.show()
with pd.option_context("display.float_format", "{:.4f}".format, "display.width", 200):
    display(ranks.set_index("feature"))

# %% [markdown]
# ### Three people, SHAP and LIME side by side
#
# The highest score, the lowest, and the person nearest the best-F1 threshold. Red bars
# push toward ">50K", blue bars push away. LIME runs with five seeds. Its stability is
# the share of top-3 inputs that each pair of runs shares. Below about 0.7, do not trust it.
# Sign agreement is the share of SHAP's top five inputs where LIME pushes the same way.
# The per-person SHAP values come from the seed-0 run.

# %%
scores = logistic_pipeline.predict_proba(explain_X)[:, 1]
picks = {
    "highest score": int(scores.argmax()),
    "lowest score": int(scores.argmin()),
    "nearest best F1": int(np.abs(scores - chosen_thresholds["best F1"]).argmin()),
}
lime_samples = settings.pick(300, 1000)


def lime_for(row, seed):
    return lime_tabular_row(logistic_pipeline, X_train[explain_columns], row,
                            num_features=len(explain_columns), num_samples=lime_samples,
                            seed=seed)  # fmt: skip


fig, axes = plt.subplots(len(picks), 2, figsize=(14, 4.2 * len(picks)))
summary = []
for (name, position), ax_row in zip(picks.items(), axes, strict=True):
    row = explain_X.iloc[position]
    shap_table = shap_row(shap_result, position)
    lime_table = lime_for(row, seed=0)
    stability = lime_stability(lambda seed, row=row: lime_for(row, seed), seeds=range(5))
    side_by_side = shap_table.merge(lime_table, on="feature", how="left").rename(
        columns={"contribution": "shap", "weight": "lime"}
    )
    print(f"{name}: probability of >50K {scores[position]:.3f}")
    display(side_by_side.head(6))
    summary.append({"person": name, "probability": scores[position],
                    "shap_lime_top3_shared": top_inputs_agree(shap_table, lime_table),
                    "sign_agree_top5": (np.sign(side_by_side["shap"].head(5))
                                        == np.sign(side_by_side["lime"].head(5))).mean(),
                    "lime_stability": stability["agreement"].mean()})  # fmt: skip
    push_plot(shap_table.head(8), "contribution", "feature", f"SHAP, {name}", ax_row[0])
    push_plot(lime_table.head(8), "weight", "rule", f"LIME, {name}", ax_row[1])
plt.tight_layout()
plt.show()

# SHAP compares each person with its background people. How many of them have no gains?
background_0 = X_train[explain_columns].sample(100, random_state=0)  # the seed-0 background
print(
    f"seed-0 background with zero capital gains: {(background_0['capital_gain'] == 0).mean():.2f}"
)
# SHAP masks each input on its own, so it can pair "Husband" with "Female".
print("training people by relationship and sex:")
display(pd.crosstab(X_train["relationship"], X_train["sex"]).loc[["Husband", "Wife"]])
pd.DataFrame(summary).set_index("person").round(3)

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **Gradient boosting ranks people best in cross-validation.** In 3-fold
#   cross-validation it reaches ROC AUC 0.926 (accuracy 0.871), against 0.500 (accuracy
#   0.760) for always predicting "50K or less". An AUC near 0.9 means a random high
#   earner scores above a random other person about 9 times in 10.
# * **The random forest is second, and the two linear models are close.** The random
#   forest gets 0.909, logistic regression 0.898, and the SGD classifier 0.893. Scores
#   vary between folds by 0.002 to 0.004 (standard deviation), so the first two gaps are
#   larger than that spread. Logistic regression and SGD are within about two standard
#   deviations, too close to call.
# * **The from-scratch metrics agree with scikit-learn.** All seven scores match, and
#   the ROC points are identical at scikit-learn's thresholds. A 101-threshold grid
#   gives an AUC of 0.8975, against the exact 0.8976.
# * **The default threshold misses four high earners in ten.** At 0.5, the logistic
#   model reaches a test recall of 0.599, where always predicting "50K or less" finds
#   none. It finds about six high earners in ten, and its precision of 0.730 means most
#   people it flags really are high earners. 0.5 is roughly where accuracy peaks, which
#   is why it looks right when accuracy is your only yardstick.
# * **The tested thresholds from 0.25 to 0.40 are close for F1.** Each is within 0.005 of
#   the best out-of-fold F1. The curve is flat near its peak, so pick inside that range
#   by what each kind of error costs you.
# * **The best-F1 threshold, 0.35, finds three high earners in four.** It lifts test
#   recall from 0.599 to 0.750 and F1 from 0.658 to 0.687. The price is lower precision
#   (0.730 to 0.634) and accuracy (0.854 to 0.840).
# * **Thresholds chosen out-of-fold hold up on the test set.** The "recall of at least
#   0.80" rule picks 0.25 for logistic regression and 0.30 for gradient boosting, and on
#   the test set they deliver recall of 0.850 and 0.833. A campaign using them would
#   reach more than 8 in 10 high earners, as planned.
# * **Gradient boosting ranks people better out-of-fold.** Its out-of-fold AUC is 0.926
#   and its average precision 0.824, against 0.898 and 0.742 for logistic
#   regression, and 0.5 and about 0.24 (the share of high earners) for random ranking.
#   On average across recall levels it flags fewer people by mistake. The two
#   precision-recall curves can still cross at some recall levels.
# * **The test set confirms that order.** Scored once, as a check of models already
#   chosen, gradient boosting gets test AUC 0.931 and average precision 0.832, against
#   0.904 and 0.755 for logistic regression. At its own best-F1 threshold (0.35) it
#   reaches test F1 0.727, against 0.687 for logistic regression at its best-F1
#   threshold.
# * **Marital status clearly leads the logistic model's explanations.** Averaged over
#   five SHAP seeds, it holds 0.3245 of all SHAP credit, and its lowest seed (0.1291)
#   beats the next input's highest (0.0611). Years of education is second in every seed.
#   For all 200 test rows, the SHAP contributions plus the starting value reproduce
#   the predicted probability to within rounding error.
# * **Below that, the SHAP ranking moves with the seed.** Each seed draws a different
#   100-person background, and the base value moves from 0.206 to 0.262. Capital gains
#   ranks anywhere from 3rd to 8th (0.0233 to 0.0480), so occupation, capital gains, and
#   relationship are too close to order. SHAP and permutation importance share 0.67 to
#   1.00 of their top three inputs.
# * **Relationship and hours per week are too close to rank.** Shuffling either
#   lowers AUC by 0.0113 on average, with a standard deviation of 0.0009.
# * **SHAP gives relationship, sex, and age more weight than permutation does.** Each
#   gets over twice the share of SHAP credit as of AUC drop. Sex, for example, gets
#   0.0677 against 0.0260.
# * **Netting capital gain and loss costs the logistic model about 0.006 ROC AUC.**
#   Cross-validated, it scores 0.898 netted and 0.904 with the two kept apart, a gap of
#   about two fold standard deviations. People with a capital loss tend to earn more,
#   but the net figure counts a loss as the opposite of a gain.
# * **The model's use of capital loss makes its ranking slightly worse.** Shuffling
#   capital loss gives a negative AUC drop (-0.0021): the ranking improves a little
#   when the column is scrambled. That fits the training comparison above, but
#   shuffling alone cannot tell us why the ranking improves.
# * **SHAP and LIME agree on direction, not on size.** They share two of their top three
#   inputs (0.667) for two of the three people, and one (0.333) for the lowest score. On
#   SHAP's top five inputs, LIME pushes the same way every time (sign agreement 1.0).
#   LIME is stable across five seeds (0.800 to 0.867, above the 0.7 bar).
# * **The clearest gap between SHAP and LIME is capital gains.** For the person near the
#   best-F1 threshold, SHAP credits his zero gains with -0.036, LIME with -0.517. SHAP
#   compares him with background people, and 0.90 of them also have no gains. That
#   probably keeps his SHAP value small, while LIME weighs what having gains would
#   change.
# * **This explains the model, not the world.** A large contribution is not a cause of
#   high income. Inputs that move together share credit in ways that can mislead.
# * **Marital status, relationship, and sex move together, so their credit is hard to
#   split.** In the training set, 15,868 husbands are men and 1 is a woman. SHAP swaps
#   each input on its own, so it builds pairs like a female husband, and their
#   contributions depend on that choice.
# * **Education and years of education carry the same information.** Each education
#   level has one value of education_num. SHAP splits their credit 0.0564 and 0.0087, so
#   together education gets 0.0651.
# * **Some records repeat across the split.** Of 9,769 test rows, 19 match a training
#   row in every column, including the survey weight and income class. There is no
#   person ID to tell us whether they are the same people. The matches include 3 of
#   the 2,290 high earners, and all rows remain in the scores.
# * **Every rate describes an unweighted 1994 sample.** The census sampling weight
#   (`fnlwgt`) is not used as a feature. 50K is in 1994 dollars, so none of it describes
#   today's workers.
#
# ## Reuse
#
# * Template: `templates/04-classification/binary_classification.py`
# * Functions: `dskit.explain` (`shap_values_for`, `shap_importance`, `shap_row`,
#   `lime_tabular_row`, `lime_stability`, `additivity_gap`, `top_inputs_agree`),
#   `dskit.tabular.metrics` (`apply_threshold`, `confusion_counts`, `accuracy`,
#   `precision_and_recall`, `f_score`, `roc_points`, `auc_from_points`,
#   `classification_summary`),
#   `dskit.tabular.thresholds` (`threshold_table`, `best_threshold`,
#   `threshold_for_recall`, `roc_plot`, `precision_recall_plot`, `sweep_plot`),
#   `dskit.tabular.model_selection.compare_models`.
