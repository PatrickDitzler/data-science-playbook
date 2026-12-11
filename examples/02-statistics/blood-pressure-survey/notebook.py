# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Which everyday factors go with a high-blood-pressure diagnosis?
#
# **Do body weight, household income, and fried-potato habits go with a
# high-blood-pressure diagnosis?** A phone survey can ask all three in seconds. If they
# line up with the diagnosis, a health campaign knows whom to reach first.
#
# About one in three US adults says a health professional has told them their blood
# pressure is high. Among the people who answered this survey, it is about four in ten.
# The weights section at the end explains the gap.
#
# Each of the three has a reason to be on the list. Lower income may mean cheaper, less
# healthy food. Higher income may mean eating out more. Weight may reflect both.
#
# The survey stores answers as number codes. So most of the work is turning codes into
# real values with the codebook, the guide that says what each code means. Next you
# check extreme values. Only then do you fit logistic regressions, models that estimate
# the chance of a yes/no outcome. Age turns out to be a stronger guide than any of the three.
#
# **Data:** CDC Behavioral Risk Factor Surveillance System (BRFSS) 2021, public domain.
# 438,693 phone interviews. The loader keeps only the columns used here.

# %%
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import statsmodels.formula.api as smf
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import box_by_group
from dskit.eda.summaries import describe_numeric
from dskit.wrangle.cleaning import (
    CodeRange,
    choose_outlier_rule,
    codebook_report,
    compare_outlier_rules,
    outlier_bounds,
    recode_with_codebook,
)

pd.set_option("display.precision", 3)
sns.set_palette("colorblind")
plt.rcParams["text.parse_math"] = False  # income labels have "$", which would start math

# %% [markdown]
# ## Load

# %%
brfss = load_dataset("brfss_2021")
print(f"{len(brfss):,} respondents")
brfss.head()

# %% [markdown]
# ## Recode the answers with the codebook
#
# Every column stores codes, not values. The codebook entries below translate them:
#
# * **`BPHIGH6`** (ever told blood pressure is high) becomes a 0/1 outcome. "Yes" and
#   "borderline, pre-hypertensive, or elevated" count as 1. "No" and "only during
#   pregnancy" count as 0, because a pregnancy-only reading is temporary.
# * **`WEIGHT2`** is stored in pounds (50-776) or as 9000 + kilograms (9023-9352).
#   You convert kilograms to whole pounds.
# * **`INCOME3`** has eleven income brackets, in order.
# * **`FRENCHF1`** (fried potatoes, including French fries and hash browns) is how
#   often. Its first digit gives the unit: 1xx per day, 2xx per week, 3xx per month.
#   300 means "less than once a month" and 555 means "never". You turn everything into
#   times per day. A month counts as 30 days. "Less than monthly" counts as once every
#   60 days. (The codebook labels 3xx "month/year", but the survey only offers months.)
#
# "Don't know", "refused", blanks, and any code not in the codebook become missing. You
# drop those people.

# %%
INCOME3_labels = ["< $10K", "$10K to < $15K", "$15K to < $20K", "$20K to < $25K",
                  "$25K to < $35K", "$35K to < $50K", "$50K to < $75K", "$75K to < $100K",
                  "$100K to < $150K", "$150K to < $200K", "$200K+"]  # fmt: skip

codebook = {
    # 1 yes, 4 borderline -> 1; 2 pregnancy only, 3 no -> 0; 7 don't know, 9 refused
    "BPHIGH6": {"map": {1: 1, 2: 0, 3: 0, 4: 1}, "missing": [7, 9]},
    # pounds as is; 9000 + kg converted to whole pounds; 7777 don't know, 9999 refused
    "WEIGHT2": {
        "ranges": [
            CodeRange(50, 776, lambda pounds: pounds),
            CodeRange(9023, 9352, lambda code: ((code - 9000) * 2.20462).round(0)),
        ],
        "missing": [7777, 9999],
    },
    # 1-11 income brackets; 77 don't know, 99 refused
    "INCOME3": {
        "map": dict(zip(range(1, 12), INCOME3_labels, strict=True)),
        "categories": INCOME3_labels,
        "ordered": True,
        "missing": [77, 99],
    },
    # times per day; 777 don't know, 999 refused
    "FRENCHF1": {
        "map": {555: 0, 300: 1 / 60},
        "ranges": [
            CodeRange(101, 199, lambda code: code - 100),
            CodeRange(201, 299, lambda code: (code - 200) / 7),
            CodeRange(301, 399, lambda code: (code - 300) / 30),
        ],
        "missing": [777, 999],
    },
}

codebook_report(brfss, codebook)

# %%
survey = recode_with_codebook(brfss, codebook)
print(f"complete answers on all four questions: {len(survey):,} of {len(brfss):,}")
survey.head()

# %% [markdown]
# ## Outliers: choose the rule from the shape of the data
#
# An outlier is a value far from the rest, often a typing error. Blood pressure is
# yes/no and income is a set of brackets, so neither can have outliers in the usual
# sense. The income chart only checks that no bracket is nearly empty. Weight and fried
# potatoes are different.

# %%
records_before = len(survey)

fig, axes = plt.subplots(1, 3, figsize=(17, 4.5))
sns.countplot(data=survey, x="INCOME3", color="darkgray", edgecolor="black", ax=axes[0])
axes[0].tick_params(axis="x", rotation=60)
axes[0].set_title("Income before outlier removal", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Income level")
sns.histplot(data=survey, x="WEIGHT2", binwidth=10, color="darkgray", ax=axes[1])
axes[1].set_title("Weight before outlier removal", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Weight (lbs)")
sns.histplot(data=survey, x="FRENCHF1", binwidth=0.2, color="darkgray", ax=axes[2])
axes[2].set_title("Fried potatoes before outlier removal", fontsize=13, fontweight="bold")
axes[2].set_xlabel("Fried potato consumption (times per day)")
plt.tight_layout()
plt.show()

# %% [markdown]
# A fence is a cut-off. Values outside it get removed. There are two common fences:
#
# * **3-SD fence:** keep values within three standard deviations (SD, the typical
#   distance from the mean) of the mean. This works when the data is roughly symmetric.
# * **IQR fence:** built from the quartiles, the values a quarter and three quarters of
#   the way up the sorted data. The interquartile range (IQR) is the gap between them.
#   A long tail does not pull quartiles around.
#
# Here is the rule. Try the 3-SD fence first. Then check skewness, a measure of how
# lopsided the data is (0 is symmetric). If it is still outside +/-0.5, the data is too
# lopsided for the 3-SD fence, so switch to the IQR fence.

# %%
weight_rules = compare_outlier_rules(survey["WEIGHT2"])
weight_rule = choose_outlier_rule(survey["WEIGHT2"], skew_limit=0.5)
print("rule chosen for weight:", weight_rule)
weight_rules

# %% [markdown]
# Fried-potato answers are far too lopsided for either fence. Most people eat them a few
# times a month. So the IQR fence would throw away believable answers such as "once a
# day". Use a common-sense range instead: up to three times a day (one per meal).
# Values such as 99 a day are almost certainly typing errors.

# %%
compare_outlier_rules(survey["FRENCHF1"])

# %% [markdown]
# Before you apply the weight fence, look at who it would remove. A skewness target is
# about the shape of the chart. It says nothing about whether a value is a mistake. A
# 320-lb adult is unusual but real. The next cell checks whether the fence removes
# errors or real people.

# %%
WEIGHT2_lower, WEIGHT2_upper = outlier_bounds(survey["WEIGHT2"], weight_rule)
outside_fence = ~survey["WEIGHT2"].between(WEIGHT2_lower, WEIGHT2_upper)
print(f"weight fence from the rule: {WEIGHT2_lower:.0f} to {WEIGHT2_upper:.0f} lbs")
heavy = (survey["WEIGHT2"] > WEIGHT2_upper).sum()
print(f"people outside it: {outside_fence.sum():,} ({heavy:,} above, "
      f"{outside_fence.sum() - heavy:,} below)")  # fmt: skip
print(f"share diagnosed outside the fence: {survey.loc[outside_fence, 'BPHIGH6'].mean():.1%}")
print(f"share diagnosed inside the fence:  {survey.loc[~outside_fence, 'BPHIGH6'].mean():.1%}")  # fmt: skip

# %% [markdown]
# The fence would remove mostly heavy people, and far more of them have a diagnosis. That
# is the very link you want to study. So the main analysis keeps every weight the
# codebook allows (50 to 776 lbs). Later you refit the main model with the fence
# applied, to see whether it changes the answer.
#
# Fried potatoes are different. Values such as 99 a day are typing errors, so the 0-3
# range is applied.

# %%
survey = survey[survey["FRENCHF1"].between(0, 3)]

records_after = len(survey)
print(f"records before outlier removal: {records_before:,}")
print(f"records after outlier removal:  {records_after:,}")
print(f"removed: {records_before - records_after:,} "
      f"({(records_before - records_after) / records_before:.1%})")  # fmt: skip
print(f"weight skewness (no weight fence): {survey['WEIGHT2'].skew():.3f}")

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
sns.histplot(data=survey, x="WEIGHT2", binwidth=10, color="darkgray", ax=axes[0])
axes[0].set_title("Weight (no fence applied)", fontsize=13, fontweight="bold")
axes[0].set_xlabel("Weight (lbs)")
sns.histplot(data=survey, x="FRENCHF1", binwidth=0.2, color="darkgray", ax=axes[1])
axes[1].set_title("Fried potatoes after outlier removal", fontsize=13, fontweight="bold")
axes[1].set_xlabel("Fried potato consumption (times per day)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Explore
#
# ### One variable at a time

# %%
bp_labels = {0: "No", 1: "Yes"}
survey_plot = survey.assign(BP=survey["BPHIGH6"].map(bp_labels))

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
sns.countplot(data=survey_plot, x="BP", order=["No", "Yes"], color="darkgray",
              edgecolor="black", ax=axes[0, 0])  # fmt: skip
axes[0, 0].set_title("High blood pressure", fontsize=13, fontweight="bold")
axes[0, 0].set_xlabel("Ever told blood pressure is high")

sns.histplot(data=survey, x="WEIGHT2", binwidth=10, color="darkgray", ax=axes[0, 1])
axes[0, 1].set_title("Weight", fontsize=13, fontweight="bold")
axes[0, 1].set_xlabel("Weight (lbs)")

# a bin width of 1/7 is one day a week
sns.histplot(data=survey, x="FRENCHF1", binwidth=0.143, color="darkgray", ax=axes[1, 0])
axes[1, 0].set_title("Fried potato consumption", fontsize=13, fontweight="bold")
axes[1, 0].set_xlabel("Times per day")

sns.countplot(data=survey, x="INCOME3", color="darkgray", edgecolor="black", ax=axes[1, 1])
axes[1, 1].tick_params(axis="x", rotation=60)
axes[1, 1].set_title("Income level", fontsize=13, fontweight="bold")
axes[1, 1].set_xlabel("Household income")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Two variables at a time

# %%
fig, axes = plt.subplots(2, 2, figsize=(15, 11))
box_by_group(survey_plot, "BP", "WEIGHT2", ax=axes[0, 0], order=["No", "Yes"])
axes[0, 0].set_title("Weight by blood-pressure status", fontsize=13, fontweight="bold")
axes[0, 0].set_xlabel("High blood pressure")
axes[0, 0].set_ylabel("Weight (lbs)")

box_by_group(survey_plot, "BP", "FRENCHF1", ax=axes[0, 1], order=["No", "Yes"])
axes[0, 1].set_title("Fried potatoes by blood-pressure status", fontsize=13, fontweight="bold")
axes[0, 1].set_xlabel("High blood pressure")
axes[0, 1].set_ylabel("Times per day")

box_by_group(survey, "INCOME3", "WEIGHT2", ax=axes[1, 0], order=INCOME3_labels)
axes[1, 0].tick_params(axis="x", rotation=60)
axes[1, 0].set_title("Weight by income level", fontsize=13, fontweight="bold")
axes[1, 0].set_ylabel("Weight (lbs)")
axes[1, 0].set_xlabel("Household income")

box_by_group(survey, "INCOME3", "FRENCHF1", ax=axes[1, 1], order=INCOME3_labels)
axes[1, 1].tick_params(axis="x", rotation=60)
axes[1, 1].set_title("Fried potatoes by income level", fontsize=13, fontweight="bold")
axes[1, 1].set_ylabel("Times per day")
axes[1, 1].set_xlabel("Household income")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Three variables at once
#
# Each panel is one income bracket. It compares the weight of people with and without
# a diagnosis.

# %%
fig, axes = plt.subplots(3, 4, figsize=(18, 13), sharey=True)
axes = axes.flatten()
for ax, level in zip(axes, INCOME3_labels, strict=False):
    box_by_group(survey_plot[survey_plot["INCOME3"] == level], "BP", "WEIGHT2", ax=ax,
                 order=["No", "Yes"], palette="Greys")  # fmt: skip
    ax.set_title(level, fontsize=12, fontweight="bold")
    ax.set_xlabel("High blood pressure")
    ax.set_ylabel("Weight (lbs)")
axes[-1].remove()
fig.suptitle("Weight by blood-pressure status within each income level", fontsize=15,
             fontweight="bold")  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Descriptive statistics

# %%
bp_table = (
    survey.groupby("BPHIGH6").size().rename("Count").to_frame()
    .assign(Proportion=lambda table: table["Count"] / len(survey))
)  # fmt: skip
income_table = (
    survey.groupby("INCOME3", observed=True).size().rename("Count").to_frame()
    .assign(Proportion=lambda table: table["Count"] / len(survey))
)  # fmt: skip
bp_table

# %%
income_table

# %%
# Kurtosis measures how often values fall far from the middle (0 here means like a
# normal bell curve)
describe_numeric(survey[["WEIGHT2", "FRENCHF1"]])

# %%
survey.groupby("BPHIGH6").agg(
    Count=("WEIGHT2", "size"),
    Mean_WEIGHT2=("WEIGHT2", "mean"),
    Median_WEIGHT2=("WEIGHT2", "median"),
    SD_WEIGHT2=("WEIGHT2", "std"),
    Mean_FRENCHF1=("FRENCHF1", "mean"),
    Median_FRENCHF1=("FRENCHF1", "median"),
    SD_FRENCHF1=("FRENCHF1", "std"),
)

# %% [markdown]
# ## A logistic regression
#
# Model 1 predicts the 0/1 diagnosis from weight, fried potatoes, and income.
#
# Income goes in as **treatment-coded** groups. Each bracket gets its own coefficient
# (its weight in the model), measured against the lowest bracket (< $10K). So read
# every income coefficient as "compared with the poorest households".

# %%
survey["INCOME3"] = survey["INCOME3"].cat.remove_unused_categories()
income_term = 'C(INCOME3, Treatment(reference="< $10K"))'

model_1 = smf.logit(f"BPHIGH6 ~ WEIGHT2 + FRENCHF1 + {income_term}", data=survey).fit(disp=0)
# tables[1] is the coefficient table; the header holds the run date, so it is left out
print(model_1.summary().tables[1])

# %% [markdown]
# ### Odds ratios with 95% confidence intervals
#
# Odds are the chance something happens divided by the chance it does not. An odds
# ratio compares the odds of a diagnosis for people one unit apart. A value of 2 means
# twice the odds, and 1 means the same odds. For an income bracket, it compares that
# bracket with the lowest one. The model works on a log scale, so the table converts
# each coefficient back to an odds ratio.
#
# The 95% confidence interval (CI) is a range of believable values for the true figure,
# given the data.
# The p-value is the chance of seeing a link at least this strong if there were really none.


# %%
def odds_ratio_table(results) -> pd.DataFrame:
    """Odds ratios, 95% confidence intervals, and p-values from a fitted logit."""
    ci_bounds = np.exp(results.conf_int())
    table = pd.DataFrame(
        {
            "odds ratio": np.exp(results.params),
            "CI low": ci_bounds[0],
            "CI high": ci_bounds[1],
            "p-value": results.pvalues,
        }
    )
    # Shorten income terms such as "C(INCOME3, ...)[T.$200K+]" to "income $200K+".
    table.index = [
        re.sub(r"^C\(INCOME3.*\)\[T\.(.*)\]$", r"income \1", name) for name in table.index
    ]
    return table.drop(index="Intercept")


odds_ratios_1 = odds_ratio_table(model_1)
odds_ratios_1

# %%
# One pound barely moves the odds, so show the odds ratio per 10 lbs, which is easier to read
weight_coef = model_1.params["WEIGHT2"]
ci_low, ci_high = model_1.conf_int().loc["WEIGHT2"]
print(f"odds ratio per 10 lbs: {np.exp(10 * weight_coef):.3f} "
      f"(95% CI {np.exp(10 * ci_low):.3f} to {np.exp(10 * ci_high):.3f})")  # fmt: skip

# %% [markdown]
# ### A check: does age explain the fried-potato sign?
#
# Model 1 does not include age, yet diagnoses rise steeply with age. If older adults also
# eat fewer fried potatoes, more fried potatoes would go with lower odds of a diagnosis.
# This is called confounding: a hidden third factor creates a misleading link. Income
# estimates could shift too, since income also changes with age.
#
# A second model adds sex and the five-year age group (`_AGEG5YR`, 13 groups). Code 14,
# "don't know/refused", is dropped.

# %%
survey_age = survey.join(
    recode_with_codebook(
        brfss,
        {
            "_AGEG5YR": {"ranges": [CodeRange(1, 13)], "missing": [14]},
            "SEXVAR": {"map": {1: "Male", 2: "Female"}},
        },
    ),
    how="inner",
)
model_3 = smf.logit(
    f"BPHIGH6 ~ WEIGHT2 + FRENCHF1 + {income_term} + C(_AGEG5YR) + SEXVAR", data=survey_age
).fit(disp=0)
model_1_same_rows = smf.logit(f"BPHIGH6 ~ WEIGHT2 + FRENCHF1 + {income_term}", data=survey_age).fit(
    disp=0
)

print(f"rows with a usable age group and sex: {len(survey_age):,}")
pd.concat(
    {
        "Model 1 (same rows)": odds_ratio_table(model_1_same_rows).loc[["WEIGHT2", "FRENCHF1"]],
        "Model 1 + age + sex": odds_ratio_table(model_3).loc[["WEIGHT2", "FRENCHF1"]],
    }
)

# %%
# Age groups are compared with the youngest group, 18-24
adjusted_odds = odds_ratio_table(model_3)
adjusted_odds[adjusted_odds.index.str.startswith("C(_AGEG5YR)")]

# %% [markdown]
# This table checks whether older adults eat fewer fried potatoes. Group 1 is 18-24 and
# group 13 is 80 and over.

# %%
survey_age.groupby("_AGEG5YR")["FRENCHF1"].mean().rename("mean fried potatoes per day").to_frame().T

# %% [markdown]
# ### Income, before and after adjusting for age and sex
#
# The same check matters for income. The table puts the income odds ratios from Model 1
# (no age) next to those from the model with age and sex. Both are fitted on the same
# rows.

# %%
income_rows = [name for name in adjusted_odds.index if name.startswith("income")]
income_compare = pd.concat(
    {
        "Model 1 (no age)": odds_ratio_table(model_1_same_rows).loc[income_rows, "odds ratio"],
        "with age + sex": adjusted_odds.loc[income_rows, "odds ratio"],
        "CI low": adjusted_odds.loc[income_rows, "CI low"],
        "CI high": adjusted_odds.loc[income_rows, "CI high"],
    },
    axis=1,
)
share_65_plus = survey_age.groupby("INCOME3", observed=True)["_AGEG5YR"].apply(
    lambda age_groups: (age_groups >= 10).mean()
)
print("share aged 65 and over, by income bracket:")
print(share_65_plus.round(2).to_string())
income_compare

# %%
fig, ax = plt.subplots(figsize=(9, 5.5))
y_pos = np.arange(len(income_compare))
ax.scatter(income_compare["Model 1 (no age)"], y_pos, color="gray", marker="x",
           label="Model 1, no age")  # fmt: skip
ax.errorbar(income_compare["with age + sex"], y_pos,
            xerr=[income_compare["with age + sex"] - income_compare["CI low"],
                  income_compare["CI high"] - income_compare["with age + sex"]],
            fmt="o", color="black", capsize=3, label="adjusted for age and sex (95% CI)")  # fmt: skip
ax.axvline(1, color="gray", linestyle="--")
ax.set_yticks(y_pos, [name.replace("income ", "") for name in income_compare.index])
ax.set_xlabel("Odds ratio vs. < $10K, also adjusted for weight and fried potatoes")
ax.set_title("High blood pressure by income bracket", fontsize=14, fontweight="bold")
ax.legend()
plt.tight_layout()
plt.show()

# %%
weight_coef_3 = model_3.params["WEIGHT2"]
ci_low_3, ci_high_3 = model_3.conf_int().loc["WEIGHT2"]
print(f"weight, adjusted for age and sex: odds ratio per 10 lbs {np.exp(10 * weight_coef_3):.3f} "
      f"(95% CI {np.exp(10 * ci_low_3):.3f} to {np.exp(10 * ci_high_3):.3f})")  # fmt: skip

# %% [markdown]
# ## How well do the models discriminate?
#
# A model always fits its own data better than new data. So you score each model on
# people it never saw.
# You set 20% of the people aside as a test set and compare the four models by
# [cross-validation](../../../docs/glossary.md#splitting-and-validation) on the other
# 80%.
# Each model is fit on four fifths of that 80% and scored on the last fifth, five times
# over, and you average the five scores.
# Comparing on the test set would make the best of four scores look better than it is.
# The test set then scores the full model once, as a check.
#
# The models above describe everyone who answered, so they use all rows on purpose.
# The four formulas compared here were chosen after seeing all rows, test rows
# included, so read the test score as a check on the comparison and not as a fresh
# result.
#
# The score is ROC AUC (area under the receiver operating characteristic curve). It is
# the chance the model ranks a random person with a diagnosis above one without. 0.5
# is a coin flip and 1.0 is perfect.
#
# The splits are stratified: every part keeps the same share of people with a diagnosis.

# %%
train, test = train_test_split(survey_age, test_size=0.2, stratify=survey_age["BPHIGH6"],
                               random_state=42)  # fmt: skip
formulas = {
    "weight + fried potatoes": "BPHIGH6 ~ WEIGHT2 + FRENCHF1",
    "Model 1: + income": f"BPHIGH6 ~ WEIGHT2 + FRENCHF1 + {income_term}",
    "age + sex + weight + fried potatoes (no income)": "BPHIGH6 ~ WEIGHT2 + FRENCHF1 + C(_AGEG5YR) + SEXVAR",
    "Model 1 + age + sex": f"BPHIGH6 ~ WEIGHT2 + FRENCHF1 + {income_term} + C(_AGEG5YR) + SEXVAR",
}
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=settings.SEED)


def cv_auc(formula):
    """Mean ROC AUC over five folds of the training part."""
    scores = []
    for fit_idx, val_idx in folds.split(train, train["BPHIGH6"]):
        fit_part, val_part = train.iloc[fit_idx], train.iloc[val_idx]
        model = smf.logit(formula, data=fit_part).fit(disp=0)
        scores.append(roc_auc_score(val_part["BPHIGH6"], model.predict(val_part)))
    return float(np.mean(scores))


auc_table = pd.Series(
    {name: cv_auc(formula) for name, formula in formulas.items()},
    name="cross-validated ROC AUC (training part)",
)
print(auc_table.round(3).to_string())

full_formula = formulas["Model 1 + age + sex"]
full_test_auc = roc_auc_score(
    test["BPHIGH6"], smf.logit(full_formula, data=train).fit(disp=0).predict(test)
)
print(f"test ROC AUC, Model 1 + age + sex (scored once): {full_test_auc:.3f}")

# %% [markdown]
# ## Does the weight fence change the answer?
#
# Refit the model with age and sex on only the people inside the 60-300 lb fence.
# Compare the main odds ratios with the version that keeps everyone.

# %%
model_3_formula = f"BPHIGH6 ~ WEIGHT2 + FRENCHF1 + {income_term} + C(_AGEG5YR) + SEXVAR"
inside_fence = survey_age[survey_age["WEIGHT2"].between(WEIGHT2_lower, WEIGHT2_upper)]
model_3_fenced = smf.logit(model_3_formula, data=inside_fence).fit(disp=0)


def headline(results, rows) -> pd.Series:
    """Weight per 10 lbs, fried potatoes, and two income brackets, as odds ratios."""
    params = results.params
    return pd.Series(
        {
            "rows": len(rows),
            "share diagnosed": rows["BPHIGH6"].mean(),
            "weight, per 10 lbs": np.exp(10 * params["WEIGHT2"]),
            "fried potatoes, per daily serving": np.exp(params["FRENCHF1"]),
            "income $50K to < $75K": np.exp(params[f"{income_term}[T.$50K to < $75K]"]),
            "income $200K+": np.exp(params[f"{income_term}[T.$200K+]"]),
        }
    )


pd.DataFrame(
    {
        "keep all weights (main)": headline(model_3, survey_age),
        "60-300 lb fence": headline(model_3_fenced, inside_fence),
    }
)

# %% [markdown]
# ## A note on survey weights
#
# BRFSS does not sample adults in proportion to the population. Some states, ages, and
# groups get extra people on purpose. So each person carries a weight (`_LLCPWT`)
# saying how many US adults they stand for.
#
# Everything above is **unweighted**. It describes the people who answered, not US
# adults as a whole. The standard errors (how uncertain each estimate is) also ignore
# how the survey picked people. The links you found still tell you something. But to
# make claims about all US adults, use the weights and a method built for survey data.
#
# Here is how much the headline share changes with weights.

# %%
weights = brfss.loc[survey.index, "_LLCPWT"]
age_weights = brfss.loc[survey_age.index, "_LLCPWT"]
aged_65_plus = (survey_age["_AGEG5YR"] >= 10).astype(float)  # groups 10-13 are 65 and over
pd.DataFrame(
    {
        "unweighted": [survey["BPHIGH6"].mean(), aged_65_plus.mean()],
        "weighted (_LLCPWT)": [
            np.average(survey["BPHIGH6"], weights=weights),
            np.average(aged_65_plus, weights=age_weights),
        ],
    },
    index=["share with high blood pressure", "share aged 65 and over"],
)

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **The codebook step drops more people than any other step.** Of 438,693 interviews,
#   307,643 have a usable answer on all four questions. Income is the answer people most
#   often hold back (85,566 "don't know" or "refused"). The people kept may differ from
#   those who held back their income.
# * **The fried-potato range removes very few people.** The 0-3 times a day range removes
#   another 928 (0.3%), which leaves 306,715 adults. Of these, 40.6% report a diagnosis.
# * **The skewness rule would have removed the people most at risk.** It picks the IQR
#   fence for weight (60 to 300 lbs), which removes 5,385 people, nearly all heavy. Of
#   them, 66.1% are diagnosed, against 40.1% of everyone else. So the main analysis keeps
#   them.
# * **Applying the weight fence barely moves the answer.** With the fence, the odds ratio
#   is 1.135 per 10 lbs instead of 1.126, and 0.378 instead of 0.381 for $200K+ income.
#   So the choice of fence does not change any conclusion here.
# * **Weight goes with higher odds of a diagnosis, even after adjusting for age.** In the
#   model with age, sex, income, and fried potatoes, each extra 10 lbs goes with odds 1.126
#   times higher (95% CI 1.124-1.128), where 1 would mean no link. On average, people
#   with a diagnosis weigh 196 lbs and people without weigh 177 lbs. The interval ignores
#   how the survey picked people, so the real uncertainty is wider.
# * **Once age is in the model, richer people have lower odds of a diagnosis.** Against
#   the lowest bracket (< $10K), the odds ratio is 0.57 at $50-75K and 0.38 at $200K+
#   (95% CI 0.36-0.40). So the richest group has about 38% of the poorest group's odds.
# * **Income adds little to prediction once age is known.** Cross-validated ROC AUC on
#   the training part rises only from 0.763 to 0.769 when income joins age, sex, weight,
#   and fried potatoes, where 0.5 is a coin flip and weight with fried potatoes alone
#   gives 0.622. The model ranks a diagnosed person
#   above an undiagnosed one 76.3% of the time without income, and 76.9% with it. The
#   test set, scored once, gives the full model 0.769. So age is the better guide to
#   whom a health campaign should reach.
# * **The $10-15K bracket looks riskier only when age is left out.** Without age, its odds
#   ratio is 1.32, but with age in the model it is 0.95 (95% CI 0.89-1.01). That bracket
#   is older: 42% are 65 or over, against 24% of the lowest bracket. The interval
#   includes 1, so this bracket may not differ from the lowest at all.
# * **The fried-potato link flips sign once age is in the model.** Without age, each
#   extra daily serving goes with lower odds (odds ratio 0.69). With age group and sex,
#   it goes with slightly higher odds: 1.087 (95% CI 1.054-1.121). The diagnosis may be
#   years old while the diet question is about the present, so people already diagnosed
#   may have cut fried food since.
# * **Age is the confounder behind the flip.** Adults aged 18-24 eat fried potatoes 0.32
#   times a day, and those 80+ only 0.17. The 80+ group has 27 times the odds of a
#   diagnosis of the 18-24 group. So leaving age out makes fried potatoes look like they
#   go with lower odds.
# * **These numbers describe the people who answered, not all US adults.** The
#   unweighted share with a diagnosis is 40.6%. With the survey weights it is 34.1%, or
#   about one in three. Age is one visible difference: adults aged 65 and over are 34.0%
#   of the people analyzed, but 21.1% of the weighted population.
#
# ## Reuse
#
# * Template: `templates/02-statistics/survey_recode.py`
# * Functions: `dskit.wrangle.cleaning.recode_with_codebook`, `codebook_report`,
#   `CodeRange`, `compare_outlier_rules`, `choose_outlier_rule`, `outlier_bounds`;
#   `dskit.eda.summaries.describe_numeric`; `dskit.eda.plots.box_by_group`.
