# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Which customers filed a claim?
#
# Can an insurer identify recent claimants from customer and car details?
# About one customer in four filed a claim.
# So a model can look accurate while missing most claimants.
#
# The file does not date each input or show whether the prior claim period overlaps
# the outcome period. This exercise cannot establish how well the model predicts future claims.
#
# This is [class imbalance](../../../docs/glossary.md#data-and-set-up): one outcome is much rarer than the
# other. [Accuracy](../../../docs/glossary.md#scores-for-predicting-categories), the share of all answers
# that are right, then rewards a model for ignoring the rare class.
#
# This notebook fits a [logistic regression](../../../docs/glossary.md#fitting), a standard model for yes/no
# outcomes. It shows why accuracy is the wrong yardstick here. Then it tests two
# rebalancing fixes: oversampling the claimants, or giving them more weight. It compares
# both with moving the decision [threshold](../../../docs/glossary.md#scores-for-predicting-categories). The
# threshold is the probability at or above which the model says "claim".
#
# **Data:** a table of 7,232 car-insurance customers. Each has a yes/no `CLAIM` flag and
# 18 customer and vehicle attributes, most already coded 0/1. The table is not shared
# here because its license is unclear. Without it, the notebook runs on
# [stand-in data](../../../docs/glossary.md#data-and-set-up) with the same columns.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import box_by_group, confusion_heatmap
from dskit.tabular.metrics import apply_threshold, classification_summary, confusion_array
from dskit.tabular.thresholds import balanced_weights, roc_plot, upsample_minority

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load the customer table
#
# | Column | Meaning |
# |---|---|
# | `CLAIM` | filed a recent claim (1) or not (0): the target |
# | `KIDSDRIV`, `HOMEKIDS` | has children who drive / children at home |
# | `AGE`, `INCOME`, `GENDER`, `EDUCATION`, `MSTATUS` | driver's age, income (dollars), gender, college education, married |
# | `HOMEOWN`, `URBANICITY` | owns a home; lives in an urban area |
# | `TRAVTIME` | commute in minutes |
# | `CAR_USE`, `BLUEBOOK`, `CAR_AGE`, `RED_CAR` | commercial use; vehicle value (dollars); vehicle age; red car |
# | `TWC` | years as a customer |
# | `CLM_BEF`, `REVOKED`, `MVR_PTS` | claim in the previous five years; license ever revoked; has traffic-record points |

# %%
insurance_df = load_dataset("insurance_claims")
print(f"{len(insurance_df):,} customers")

# %% [markdown]
# ## Split 60 / 20 / 20
#
# This is a train/validation/test split. The [training set](../../../docs/glossary.md#splitting-and-validation)
# fits the models. The validation set compares them. You use the
# [test set](../../../docs/glossary.md#splitting-and-validation) once, at the end, on the chosen model. A test
# set the model never saw gives an honest score for new customers.

# %%
predictors = [column for column in insurance_df.columns if column != "CLAIM"]

Train, holdout = train_test_split(insurance_df, test_size=0.4, random_state=settings.SEED)
Validate, Test = train_test_split(holdout, test_size=0.5, random_state=settings.SEED)

print(
    f"Training rows: {len(Train):,}, validation rows: {len(Validate):,}, test rows: {len(Test):,}"
)

# %% [markdown]
# ## Explore the training set

# %%
Train.describe().T

# %%
# Claim rate for customers with and without each yes/no attribute
binary_cols = [column for column in predictors if set(Train[column].unique()) <= {0, 1}]
rates = pd.DataFrame(
    {"if 0": [Train.loc[Train[column] == 0, "CLAIM"].mean() for column in binary_cols],
     "if 1": [Train.loc[Train[column] == 1, "CLAIM"].mean() for column in binary_cols]},
    index=binary_cols,
)  # fmt: skip
rates["difference"] = rates["if 1"] - rates["if 0"]
rates = rates.sort_values("difference")

ax = rates[["if 0", "if 1"]].plot.barh(figsize=(8, 7), color=["tab:gray", "tab:red"])
ax.axvline(Train["CLAIM"].mean(), color="black", linestyle=":", label="overall rate")
ax.set_xlabel("Claim rate")
ax.set_title("Claim rate by yes/no attribute", fontweight="bold")
ax.legend(loc="lower right")
plt.tight_layout()
plt.show()

# %%
numeric_cols = [column for column in predictors if column not in binary_cols]
fig, axes = plt.subplots(2, (len(numeric_cols) + 1) // 2, figsize=(15, 8))
for ax, column in zip(axes.flatten(), numeric_cols, strict=False):
    box_by_group(Train, "CLAIM", column, ax=ax, order=[0, 1], labels=["no claim", "claim"])
    ax.set_title(column, fontweight="bold")
    ax.set_xlabel("")
for ax in axes.flatten()[len(numeric_cols) :]:
    ax.remove()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Logistic regression on the training set
#
# Every attribute goes into the model as it is. Each yes/no attribute is coded 0/1.
#
# Odds compare claiming with not claiming: odds of 1/3 mean one claim per three
# non-claims. The coefficient is how much the log-odds (the logarithm of the odds)
# change when the attribute is present. Its odds ratio is easier to read. It says how
# many times the odds of a claim are multiplied. An odds ratio of 2 doubles the odds.
# One of 0.5 halves them.
#
# The table also gives a 95% [confidence interval](../../../docs/glossary.md#statistics): the range of odds
# ratios compatible with the data under the model's assumptions, including independent customers.
# The [p-value](../../../docs/glossary.md#statistics) measures how often a link at least this strong
# would appear if the attribute had no link and those assumptions held.
# The table checks 18 attributes without adjusting for multiple tests.
# Treat individual links as leads to check in new data.

# %%
formula = "CLAIM ~ " + " + ".join(predictors)

logit_model = smf.logit(formula, data=Train).fit(disp=0)
logit_model.summary()


# %%
def odds_ratio_table(model):
    """Coefficients, odds ratios with 95% confidence intervals, and p-values."""
    ci_bounds = np.exp(model.conf_int())
    return pd.DataFrame(
        {
            "coefficient": model.params,
            "odds ratio": np.exp(model.params),
            "OR 2.5%": ci_bounds[0],
            "OR 97.5%": ci_bounds[1],
            "p-value": model.pvalues,
        }
    )


odds_ratios = odds_ratio_table(logit_model)
print(f"Coefficient for KIDSDRIV: {logit_model.params['KIDSDRIV']:.2f}")
print(f"Odds ratio for URBANICITY: {odds_ratios.loc['URBANICITY', 'odds ratio']:.2f}")
odds_ratios.sort_values("odds ratio", ascending=False)

# %% [markdown]
# ## Validation: accuracy against recall
#
# This uses the usual 0.5 threshold: a customer is flagged if the model gives them a
# claim probability of one half or more.
#
# The [confusion matrix](../../../docs/glossary.md#scores-for-predicting-categories) is a table of right and
# wrong answers by class. Here it is built on the validation set. A true positive is a
# real claimant the model flags. From the matrix comes
# [recall](../../../docs/glossary.md#scores-for-predicting-categories) (also called sensitivity, the label the
# printouts use): the share of real claimants the model catches. Compare that with
# overall accuracy.

# %%
logit_probs_validate = logit_model.predict(Validate)

logit_class_validate = apply_threshold(logit_probs_validate, 0.5)

conf_matrix_validate = confusion_array(Validate["CLAIM"], logit_class_validate)
confusion_heatmap(conf_matrix_validate, labels=["no claim", "claim"],
                  title="Validation, original model")  # fmt: skip
plt.show()

validate_summary = classification_summary(Validate["CLAIM"], logit_class_validate)
print(f"True positives (claims predicted correctly): {conf_matrix_validate[1, 1]}")
print(f"Accuracy: {validate_summary['accuracy']:.2%}")
print(f"Sensitivity: {validate_summary['sensitivity']:.2%}")

# %%
# The ROC (receiver operating characteristic) curve shows every threshold at once.
# AUC, the area under that curve, is the chance that a random claimant scores higher
# than a random non-claimant (0.5 is guessing, 1 is perfect).
fpr_validate, tpr_validate, _ = roc_curve(Validate["CLAIM"], logit_probs_validate)
roc_plot({"original model": (fpr_validate, tpr_validate)}, title="ROC, original model")
plt.show()

auc_value = roc_auc_score(Validate["CLAIM"], logit_probs_validate)
print(f"AUC: {auc_value:.2f}")

# %% [markdown]
# ## Rebalancing the training set
#
# [Oversampling](../../../docs/glossary.md#scores-for-predicting-categories) copies claimants at random from
# the training set until both classes are the same size. The model then sees as many claims as non-claims while it learns.
# Leave the validation and test sets alone. They must reflect the real mix of customers.

# %%
oversample_X, oversample_y = upsample_minority(
    Train[predictors], Train["CLAIM"], random_state=settings.SEED
)
oversample = oversample_X.assign(CLAIM=oversample_y)

oversample["CLAIM"].value_counts().rename("rows").to_frame()

# %%
logit_oversample = smf.logit(formula, data=oversample).fit(disp=0)

logit_probs_oversample = logit_oversample.predict(Validate)

logit_class_oversample = apply_threshold(logit_probs_oversample, 0.5)

conf_matrix_oversample = confusion_array(Validate["CLAIM"], logit_class_oversample)
confusion_heatmap(conf_matrix_oversample, labels=["no claim", "claim"],
                  title="Validation, oversampled model")  # fmt: skip
plt.show()

oversample_summary = classification_summary(Validate["CLAIM"], logit_class_oversample)
print(f"Accuracy: {oversample_summary['accuracy']:.2%}")
print(f"Sensitivity: {oversample_summary['sensitivity']:.2%}")
print(f"AUC: {roc_auc_score(Validate['CLAIM'], logit_probs_oversample):.2f}")

# %% [markdown]
# ### The alternative: class weights
#
# Instead of copying rows, you can make each claimant count for more during fitting.
# These are [class weights](../../../docs/glossary.md#scores-for-predicting-categories). "Balanced" weights
# give each class the same total weight. Each row gets `n / (2 * class count)`. The
# model is a binomial GLM (generalized linear model). It is the same logistic
# regression, written in a form that accepts weights.

# %%
logit_weighted = smf.glm(formula, data=Train, family=sm.families.Binomial(),
                      freq_weights=balanced_weights(Train["CLAIM"])).fit()  # fmt: skip
logit_probs_weighted = logit_weighted.predict(Validate)
print(f"AUC: {roc_auc_score(Validate['CLAIM'], logit_probs_weighted):.2f}")

# %% [markdown]
# ### One table, five ways to decide
#
# The rows compare five options:
#
# 1. Predict "no claim" for everyone.
# 2. The original model at 0.5.
# 3. The original model with its threshold lowered to the training claim rate. No
#    rebalancing at all.
# 4. The oversampled model.
# 5. The class-weighted model.
#
# [Precision](../../../docs/glossary.md#scores-for-predicting-categories) is the share of flagged customers
# who really claim. Specificity is the share of non-claimants correctly left alone. A good option keeps both high while catching
# most claimants.

# %%
train_claim_rate = Train["CLAIM"].mean()
candidates = {
    "Always 'no claim'": (np.zeros(len(Validate)), 0.5),
    "Original, t = 0.5": (logit_probs_validate, 0.5),
    f"Original, t = {train_claim_rate:.2f} (claim rate)": (logit_probs_validate, train_claim_rate),
    "Oversampled, t = 0.5": (logit_probs_oversample, 0.5),
    "Class-weighted, t = 0.5": (logit_probs_weighted, 0.5),
}
comparison = pd.DataFrame(
    {
        name: {
            **classification_summary(Validate["CLAIM"], apply_threshold(proba, threshold)),
            "AUC": roc_auc_score(Validate["CLAIM"], proba),
        }
        for name, (proba, threshold) in candidates.items()
    }
).T[["accuracy", "sensitivity", "specificity", "precision", "AUC"]]
comparison

# %%
roc_plot(
    {"original": logit_probs_validate, "oversampled": logit_probs_oversample,
     "class-weighted": logit_probs_weighted},
    y_true=Validate["CLAIM"], title="ROC on the validation set",
)  # fmt: skip
plt.show()

# %%
# The intercept is the model's baseline log-odds when every input is 0.
# Compare the same attribute across the three fits.
pd.DataFrame(
    {
        "original": np.exp(logit_model.params),
        "oversampled": np.exp(logit_oversample.params),
        "class-weighted": np.exp(logit_weighted.params),
    }
)

# %% [markdown]
# ## Final check on the test set
#
# For this insurer, a missed claimant costs more than a false alarm. So recall
# matters more than accuracy. Oversampling, class weights, and a lowered threshold give
# a similar trade-off above. The lowered threshold needs no refit and keeps the
# original scores. So the original model at the training claim rate
# goes forward. The test set is used once, here.

# %%
logit_probs_test = logit_model.predict(Test)

logit_class_test = apply_threshold(logit_probs_test, train_claim_rate)

conf_matrix_test = confusion_array(Test["CLAIM"], logit_class_test)
test_summary = classification_summary(Test["CLAIM"], logit_class_test)
auc_value_test = roc_auc_score(Test["CLAIM"], logit_probs_test)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
confusion_heatmap(conf_matrix_test, labels=["no claim", "claim"],
                  title=f"Test, original model, t = {train_claim_rate:.2f}",
                  ax=axes[0])  # fmt: skip
fpr_test, tpr_test, _ = roc_curve(Test["CLAIM"], logit_probs_test)
roc_plot({f"original (AUC {auc_value_test:.2f})": (fpr_test, tpr_test)},
         title="ROC on the test set", ax=axes[1])  # fmt: skip
plt.tight_layout()
plt.show()

print(f"True positives (claims predicted correctly): {conf_matrix_test[1, 1]}")
baseline = np.zeros(len(Test), dtype=int)
pd.DataFrame.from_dict(
    {
        "Always 'no claim'": {
            **classification_summary(Test["CLAIM"], baseline),
            "AUC": roc_auc_score(Test["CLAIM"], baseline),
        },
        "Chosen model": {**test_summary, "AUC": auc_value_test},
    },
    orient="index",
)

# %% [markdown]
# ## Scoring new customers
#
# Both models score three made-up customer profiles. The oversampled model trained on
# a 50/50 mix. That can shift its scores even when it ranks customers much the same way.
# These profiles have no observed outcomes, so they cannot tell us which scores are
# closer to real claim rates.

# %%
# The three profiles: an urban commuter with a recent claim and traffic points,
# a rural homeowner with no history, and an urban family that is otherwise average
new_customers = pd.DataFrame(
    {
        "KIDSDRIV": [0, 0, 1], "AGE": [34, 52, 45], "HOMEKIDS": [1, 0, 1],
        "INCOME": [38_000, 95_000, 60_000], "HOMEOWN": [0, 1, 1], "MSTATUS": [0, 1, 1],
        "GENDER": [1, 0, 1], "EDUCATION": [0, 1, 1], "TRAVTIME": [45, 20, 30],
        "CAR_USE": [1, 0, 0], "BLUEBOOK": [9_500, 22_000, 15_000], "TWC": [2, 10, 5],
        "RED_CAR": [0, 1, 0], "CLM_BEF": [1, 0, 0], "REVOKED": [0, 0, 0], "MVR_PTS": [1, 0, 0],
        "CAR_AGE": [9, 4, 8], "URBANICITY": [1, 0, 1],
    },
    index=["urban commuter, prior claim", "rural homeowner, clean record", "urban family"],
)  # fmt: skip

pd.DataFrame(
    {
        "P(claim), oversampled model": logit_oversample.predict(new_customers).to_numpy(),
        "P(claim), original model": logit_model.predict(new_customers).to_numpy(),
    },
    index=new_customers.index,
)

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **Accuracy hides a model that misses most claimants.** At the 0.5 threshold, the
#   model is 77.5% accurate on the validation set, against 74.6% for always predicting
#   "no claim". Its recall is 38.6%, so it catches fewer than 4 claimants in 10 and
#   misses the rest. The always-"no claim" rule catches none, so accuracy alone cannot
#   tell them apart.
# * **Rebalancing gives a similar trade-off to lowering the threshold.** Recall and
#   accuracy are 73.9% and 70.7% with oversampling, 75.0% and 70.5% with class weights,
#   and 75.0% and 70.7% for the original model at a threshold of 0.26 (the training
#   claim rate). Each catches about 3 claimants in 4, against 38.6% at 0.5, and only the
#   lower threshold needs no refit.
# * **Rebalancing does not rank customers any better.** AUC is 0.785 for the original
#   and the oversampled model and 0.786 with class weights, against 0.5 for guessing.
#   With any of them, a random claimant scores above a random non-claimant about 79% of
#   the time. The odds ratio for traffic points (`MVR_PTS`) moves from 1.26 to 1.13
#   with oversampling.
# * **Living in a city has the strongest link with claiming.** Urban customers have 11.8
#   times the odds of a claim (95% confidence interval 8.7 to 16.1), with the other
#   attributes held fixed. An odds ratio of 1 would mean no link, so this one is large.
#   This is a link in the data, not proof that city life is the reason.
# * **Commercial use, a revoked license, and a past claim come next.** Their odds ratios
#   are 2.75, 2.10, and 1.68 (a claim in the previous five years). Married customers have
#   0.46 times the odds, less than half, with the rest held fixed. These are links in
#   the data, not causes.
# * **On the test set, the chosen model catches about 3 claimants in 4.** At a threshold
#   of 0.26 it finds 294 claimants, a recall of 75.2%, where always predicting "no
#   claim" finds none. Its precision is 49.0%, so about half the customers it flags
#   really claim. Its accuracy, 72.1%, is a little below the always-"no claim" rule,
#   because it accepts false alarms to find claimants.
# * **The test set confirms the ranking.** Test AUC is 0.81, against 0.5 for guessing. A
#   random claimant scores above a random non-claimant about 81% of the time.
# * **The oversampled model gives the urban family a higher score.** It gives 0.403
#   against 0.185 for the original model. Neither score has been checked against real
#   claim rates for similar customers.
# * **A few vehicle ages are wrong.** `CAR_AGE` has a minimum of -3 years. The notebook
#   keeps these rows as they are.
#
# ## Reuse
#
# * Template: `templates/04-classification/imbalanced_classification.py`
# * Functions: `dskit.tabular.thresholds.upsample_minority`, `balanced_weights`,
#   `roc_plot`; `dskit.tabular.metrics.classification_summary`, `confusion_array`,
#   `apply_threshold`; `dskit.eda.plots.confusion_heatmap`, `box_by_group`.
