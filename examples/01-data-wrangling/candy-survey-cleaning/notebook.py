# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # From a messy candy survey to a model-ready table
#
# **This notebook asks whether a person's candy ratings say anything about who they
# are.** Before you can ask, the survey has to be usable. Real surveys rarely are, so
# most of the work here is cleaning.
#
# People type answers into free-text boxes. The same country is spelled many ways.
# Ages say "old enough". Ratings are left blank. This notebook cleans one such survey,
# step by step, into a table a model can use.
#
# Then you train a model that guesses gender from the ratings alone. You compare it
# with a baseline: a model that always guesses the most common answer. A model has to
# beat that simple guess to show it learned anything.
#
# **Data:** the 2017 Candy Hierarchy survey. Its authors published it for anyone to
# analyze. It is not copied into this repo. About 2,500 people rated more than 100
# treats as JOY, MEH, or DESPAIR. The loader drops the free-text comment and "other"
# columns, so no personal comments reach this notebook.

# %%
import re

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.compose import make_column_transformer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.summaries import data_quality
from dskit.wrangle.cleaning import (
    bin_with_unknown,
    clean_column_names,
    coerce_numeric,
    dedupe_by_keys,
)

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load and take a first look

# %%
candy = load_dataset("candy_2017")

# Take a quality snapshot after every cleaning step, so you can compare them at the end
quality_log = {"raw": data_quality(candy)}
print(candy.shape)
# The state/province column is free text, so it stays hidden
candy[["Q1: GOING OUT?", "Q2: GENDER", "Q3: AGE", "Q6 | 100 Grand Bar", "Q6 | Kit Kat"]].head()

# %%
candy[["Q1: GOING OUT?", "Q2: GENDER"]].apply(
    lambda column: column.value_counts(dropna=False)
).fillna(0)

# %%
print("distinct country answers:", candy["Q4: COUNTRY"].nunique())
print("age answers that are blank:", int(candy["Q3: AGE"].isna().sum()))
not_a_number = pd.to_numeric(candy["Q3: AGE"], errors="coerce").isna()
print(
    "age answers that are text, not a number:", int((not_a_number & candy["Q3: AGE"].notna()).sum())
)

# %% [markdown]
# ## Clean
#
# Each step is short, and most use a small function from `dskit.wrangle.cleaning`.
# The free-text answers come first, because they need the most judgment.
#
# ### Fix the column names
#
# The file was saved with one text encoding and read with another. So the curly
# apostrophe in names such as "Hershey's" shows up as `Õ`.

# %%
candy = clean_column_names(candy, {"Õ": "'"})
[column for column in candy.columns if "Hershey" in column]

# %% [markdown]
# ### Country: tidy the text, then apply a rule
#
# First make every answer plain: lower case, letters only, single spaces. Then a few
# short forms are looked up in a small alias table. Everything else goes through one
# rule, in this order:
#
# 1. mentions Canada: `Canada`;
# 2. names a European country: `Europe`;
# 3. starts with "us" or "united", or mentions America: `USA`;
# 4. anything else, including blanks: `Other`.
#
# A rule is easier to check than a long list of spellings. It also copes with typos
# such as "United Statss". It will miss a few, such as "Unied States".
# The template uses a list of spellings instead (`consolidate_categories`), which is
# simpler to set up. Its counts differ from the ones here.

# %%
ALIASES = {"u s": "USA", "u s a": "USA", "murica": "USA", "merica": "USA", "can": "Canada",
           "uk": "Europe", "u k": "Europe"}  # fmt: skip
EUROPEAN = {"kingdom", "england", "scotland", "ireland", "france", "germany", "netherlands",
            "spain", "sweden", "denmark", "finland", "greece", "switzerland", "europe"}  # fmt: skip


def plain(text):
    """Lower case, letters only, single spaces."""
    return " ".join(re.sub(r"[^a-z]+", " ", str(text).lower()).split())


def region(answer):
    if pd.isna(answer):
        return "Other"
    text = plain(answer)
    if text in ALIASES:
        return ALIASES[text]
    if "canada" in text:
        return "Canada"
    if EUROPEAN & set(text.split()):
        return "Europe"
    if text.startswith(("us", "united", "the united")) or "america" in text:
        return "USA"
    return "Other"


print("distinct country answers before:", candy["Q4: COUNTRY"].nunique())
candy["Q4: COUNTRY"] = candy["Q4: COUNTRY"].map(region)
candy["Q4: COUNTRY"].value_counts()

# %% [markdown]
# ### Age: numbers first, then bands, then an `unknown` band
#
# People typed their ages as text. Anything that is not a number ("old enough") or not
# a believable age (above 100) becomes missing. Missing ages get their own `unknown`
# band at the end, so you keep those people instead of dropping them.

# %%
print("distinct age answers:", candy["Q3: AGE"].nunique())
age = coerce_numeric(candy["Q3: AGE"], upper=100)
print("unusable ages:", int(age.isna().sum()))
candy["Q3: AGE"] = bin_with_unknown(
    age,
    bins=[-float("inf"), 24, 39, 54, float("inf")],
    labels=["under 25", "25 to 39", "40 to 54", "55 and over"],
    unknown_first=False,
)
quality_log["free text tidied"] = data_quality(candy)
candy["Q3: AGE"].value_counts(sort=False)

# %% [markdown]
# ### One row per person, and only columns you can use
#
# Identical rows are only one kind of duplicate. Someone who sent the form twice has
# two rows with the same `Internal ID`, but their answers may differ. So you remove
# duplicates by ID, not by matching whole rows. Then the ID has done its job. The
# state/province answer is free text. `Unnamed: 113` is an empty export column.

# %%
print(f"identical rows: {candy.duplicated().sum()}, "
      f"repeated IDs: {candy['Internal ID'].duplicated().sum()}")  # fmt: skip
candy = dedupe_by_keys(candy, "Internal ID").drop(
    columns=["Internal ID", "Q5: STATE, PROVINCE, COUNTY, ETC", "Unnamed: 113"]
)
quality_log["one row per person"] = data_quality(candy)
candy.shape

# %% [markdown]
# ### Gender
#
# The model at the end guesses gender. So you keep only rows with one of the two most
# common answers. Blank answers go, and so do the other two options. Those have too few
# people for a model to learn from.

# %%
print(candy["Q2: GENDER"].value_counts(dropna=False))
kept = candy["Q2: GENDER"].isin(["Male", "Female"])
blank = candy["Q2: GENDER"].isna().sum()
print(f"blank: {blank}, other answers: {(~kept).sum() - blank}")
candy = candy[kept]
quality_log["gender filtered"] = data_quality(candy)
candy.shape

# %% [markdown]
# ### Fill the remaining gaps with explicit values
#
# Give every blank its own label, `SKIPPED`, instead of guessing what the person meant.

# %%
print("missing going-out answers:", candy["Q1: GOING OUT?"].isna().sum())
candy = candy.fillna("SKIPPED").reset_index(drop=True)
print("missing cells left:", candy.isna().sum().sum())
quality_log["clean"] = data_quality(candy)

# %% [markdown]
# ## Before and after
#
# Here is every snapshot in one table. The first row is the raw file. Each later row
# shows the table after one cleaning step.

# %%
quality_table = pd.DataFrame(quality_log).T
count_columns = ["rows", "columns", "duplicate rows", "missing cells"]
quality_table[count_columns] = quality_table[count_columns].astype(int)
quality_table

# %% [markdown]
# Duplicate rows *grow* as you drop columns and fill gaps. They are not repeat forms,
# because the IDs are unique. They are different people who gave the same few
# answers. Most of them rated no treat at all.

# %%
rating_columns = [column for column in candy.columns if column.startswith("Q6 | ")]
rated_nothing = (candy[rating_columns] == "SKIPPED").all(axis=1)
print(f"respondents who rated no treat: {rated_nothing.sum()} of {len(candy)}")

# %%
fig, ax = plt.subplots(figsize=(8, 4))
quality_table["rows"].plot.barh(ax=ax, color=sns.color_palette("colorblind")[0])
ax.invert_yaxis()
ax.set_xlabel("Rows")
ax.set_title("Rows left after each cleaning step", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Which treats bring joy and which bring despair?
#
# For each treat, count the JOY and DESPAIR answers. JOY minus DESPAIR gives a net
# score. Sort by it to rank the whole list.

# %%
ratings = candy[rating_columns]
treat_scores = pd.DataFrame(
    {"joy": (ratings == "JOY").sum(), "despair": (ratings == "DESPAIR").sum()}
)
treat_scores["net"] = treat_scores["joy"] - treat_scores["despair"]
treat_scores = treat_scores.sort_values("net", ascending=False)
treat_scores.index = treat_scores.index.str.removeprefix("Q6 | ")
pd.concat([treat_scores.head(5), treat_scores.tail(5)])

# %%
extremes = pd.concat([treat_scores.head(10), treat_scores.tail(10)])
colors = sns.color_palette("colorblind")
fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(extremes.index, extremes["net"],
        color=[colors[2] if net > 0 else colors[3] for net in extremes["net"]])  # fmt: skip
ax.axvline(0, color="black", linewidth=1)
ax.invert_yaxis()
ax.set_xlabel("JOY count minus DESPAIR count")
ax.set_title("Ten most loved and ten most hated treats", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Inputs and target
#
# The target, the thing the model tries to guess, is gender as 1 (male) or 0 (female).
# The inputs are the candy ratings only. Age, country, going-out, and the two trivia
# questions stay out. That keeps the question to "what do ratings alone reveal?".

# %%
is_male = (candy["Q2: GENDER"] == "Male").astype(int)
print("rating columns used as inputs:", len(rating_columns))
is_male.value_counts(normalize=True).rename({0: "female", 1: "male"})

# %% [markdown]
# ## Do candy ratings predict gender?
#
# First split the people into two groups. The model learns from the training set. The
# test set stays hidden until the end, like an exam the model has not seen. The split
# is stratified: both groups keep the same share of men and women as the full table.
#
# One-hot encoding turns each answer into its own 0/1 column, because models need
# numbers, not words. Put the encoder inside the pipeline (a chain of steps fitted
# together), so it learns the answers from the training rows only. That keeps the test
# rows unseen, which makes the test score honest.
#
# You compare two models. Logistic regression is a simple model that outputs a
# probability. The baseline always guesses the most common gender.
#
# Accuracy is the share of guesses that are right. Cross-validation (CV) gives a
# steadier estimate. It splits the training rows into several parts, trains on all but
# one, scores on the one left out, and repeats. The table shows the average and the
# spread of those scores.
#
# The test table adds ROC AUC (area under the receiver operating characteristic curve).
# It asks how often the model gives a real male a higher score than a real female.
# 0.5 is a coin toss and 1 is perfect.

# %%
X_train, X_test, y_train, y_test = train_test_split(
    candy[rating_columns], is_male, test_size=0.2, stratify=is_male, random_state=42
)
print(f"training rows: {len(X_train)}, test rows: {len(X_test)}")

encoder = make_column_transformer(
    (OneHotEncoder(handle_unknown="ignore", drop="first"), rating_columns)
)
models = {
    "Majority baseline": make_pipeline(encoder, DummyClassifier(strategy="most_frequent")),
    # A small C keeps the weights small, so the model does not memorize rare answers
    "Logistic regression": make_pipeline(encoder, LogisticRegression(C=0.1, max_iter=2000)),
}

cv = StratifiedKFold(n_splits=settings.CV_FOLDS, shuffle=True, random_state=42)
cv_scores = pd.DataFrame(
    {name: cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
     for name, model in models.items()}
).agg(["mean", "std"]).T  # fmt: skip
cv_scores.columns = ["CV accuracy (mean)", "CV accuracy (std)"]
cv_scores

# %%
test_results = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    proba = model.predict_proba(X_test)[:, 1]
    test_results[name] = {
        "test accuracy": accuracy_score(y_test, model.predict(X_test)),
        "test ROC AUC": roc_auc_score(y_test, proba),
    }
pd.DataFrame(test_results).T

# %% [markdown]
# The chart shows which ratings push the guess toward "male" or "female". Each
# coefficient is the weight the model gives one answer. Each weight is measured against
# a DESPAIR answer for the same treat, so no DESPAIR answer appears in the chart. Only
# the largest in each direction are shown.

# %%
logistic = models["Logistic regression"]
coefficients = pd.Series(
    logistic[-1].coef_[0], index=logistic[0].get_feature_names_out()
).sort_values()
coefficients.index = coefficients.index.str.replace("onehotencoder__Q6 | ", "", regex=False)
print("one-hot columns the model sees:", len(coefficients))
top_weights = pd.concat([coefficients.head(8), coefficients.tail(8)])
bar_colors = [colors[0] if weight > 0 else colors[1] for weight in top_weights.values]

fig, ax = plt.subplots(figsize=(9, 7))
ax.barh(top_weights.index, top_weights.values, color=bar_colors)
ax.axvline(0, color="black", linewidth=1)
ax.set_xlabel("Coefficient (positive = more likely male)")
ax.set_title("Ratings that move the gender prediction most", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.show()
top_weights.round(3)

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **The cleaned table has no gaps.** 2,460 raw answers become 2,306 rows and 107
#   columns, and missing cells drop from 80,758 to none. You removed 41 blank gender
#   answers and 113 "other" or "rather not say" answers. The public file had no
#   repeated IDs.
# * **Free text groups well.** On all 2,460 raw answers, a short alias table and a
#   four-step rule turn 128 country spellings into four regions: USA 2,032, Canada 227,
#   Europe 74, Other 127. The rule misses a few typos such as "Unied States", so a few
#   US answers may sit in Other.
# * **Unusable ages are kept, not thrown away.** 112 ages were unusable (84 blank, 25 text
#   such as "old enough", 3 above 100). They land in an `unknown` band, so those people
#   stay in the table.
# * **About a quarter of people rated nothing.** 601 of the 2,306 people kept left every
#   treat blank. They make up most of the 534 "duplicate" rows in the clean table. They
#   tell you nothing about taste, so you might drop them before studying preferences.
# * **Full-sized candy bars win, broken glow sticks lose.** "Any full-sized candy bar"
#   has the best net score (+1,463 JOY minus DESPAIR), with Reese's Peanut Butter Cups
#   and Kit Kat next. The joke entries are the most hated: broken glow stick (-1,512),
#   baseball-card gum, and white bread.
# * **Ratings say a little about gender, not much.** The logistic regression scores
#   0.681 accuracy in cross-validation, against 0.636 for always guessing "male". So it
#   guesses right for about 68% of people, only a few points above that baseline. On the
#   test set it scores 0.667 accuracy and ROC AUC 0.686 (0.5 is a coin toss), but with
#   only 462 test rows that small gain could be chance, so lean on the CV figure.
# * **Joke and niche items carry many of the biggest weights.** JOY for a Reggie Jackson
#   Bar or Chick tracts leans male, and JOY for Kinder Happy Hippo, pencils, or chips
#   leans female. Real candies such as Mike and Ike and Lindt Truffle also appear. Do
#   not use ratings to guess who someone is.
#
# ## Reuse
#
# * Template: `templates/01-data-wrangling/cleaning_pipeline.py`
# * Functions: `dskit.wrangle.cleaning.clean_column_names`, `dedupe_by_keys`,
#   `coerce_numeric`, `bin_with_unknown`;
#   `dskit.eda.summaries.data_quality` for the before/after table.
