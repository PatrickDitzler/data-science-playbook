# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Screening from symptoms: trading precision for recall with class weights
#
# A screening test that misses infected people is worse than one that sends a few
# healthy people for a second test. This notebook trains a small
# [neural network](../../../docs/glossary.md#patterns-time-and-text) to flag
# likely COVID-19 positives. It uses five self-reported symptoms, sex, and contact
# history. Only about one test in nineteen is positive.
#
# Trained the plain way on such data, a network learns to say "negative". It still
# scores high accuracy. One fix is to give the rare class more weight during training,
# so it catches more positives. The question is how much precision that costs.
#
# The tests span seven weeks in spring 2020. A screen is built on past tests and used on
# future ones. So you train on the earlier weeks and test on the last ones. The data
# changed a lot over those weeks, and you will see what that does to the numbers.
# This is a teaching example on tests from spring 2020, not a medical tool.
#
# Terms you will see throughout:
#
# * [recall](../../../docs/glossary.md#scores-for-predicting-categories) (also called sensitivity), the share of real positives the model
#   catches;
# * [precision](../../../docs/glossary.md#scores-for-predicting-categories), the share of flagged people who really are positive;
# * [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), the share of all answers that are right. With rare positives it
#   stays high even when the model misses them all;
# * [F1](../../../docs/glossary.md#scores-for-predicting-categories), one score that balances recall and precision. It is high only when both
#   are high;
# * [threshold](../../../docs/glossary.md#scores-for-predicting-categories), the score at or above which the model flags someone as positive.
#
# A class this rare is a case of [class imbalance](../../../docs/glossary.md#data-and-set-up): one outcome far
# outnumbers the other.
#
# **Data:** COVID-19 test results with symptoms, published by the Israeli Ministry of
# Health (2020). The table is not shared here. The notebook uses a local copy if you
# have one. Otherwise it uses [stand-in data](../../../docs/glossary.md#data-and-set-up) with the same
# columns (see `docs/data-sources.md`).

# %%
# Stop with the install command if this notebook's libraries are missing.
from dskit.extras import require

require("deep")

# %%
from dskit import device

DEVICE = device.pick("auto", "keras")  # before TensorFlow loads; DSKIT_DEVICE overrides "auto"

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.stats import spearmanr
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_dataset
from dskit.deep.keras_tabular import build_dense_classifier, predict_proba
from dskit.deep.training import (
    balanced_class_weights,
    early_stopping,
    epochs_run,
    plot_history,
    set_seed,
)
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.thresholds import threshold_table

pd.set_option("display.precision", 4)
set_seed(settings.SEED)

# %% [markdown]
# ## Load and clean
#
# Each row is one test. It records five symptoms, age 60 or over, sex, possible
# exposure, and the result. The row ID is not used. The test date is not an input
# either, but it decides which tests you train on and which you test on.

# %%
covid = load_dataset("covid_symptoms")
print(f"{len(covid):,} tests")
covid.info()

# %%
for column in covid.iloc[:, 2:].columns:
    unique_values = covid[column].unique()
    print(f"Unique values in {column}: {list(unique_values)}")

# %% [markdown]
# Drop the few tests whose result is `other` (neither positive nor negative). Then look
# at how the tests change from week to week: how many there are, the positive share,
# what is missing, and how often positives report any symptom. This table covers every
# week, the last ones included, because it is the reason to split by date. No model
# setting is chosen from it.

# %%
covid = covid[covid["Corona"] != "other"].copy()
covid["Test_date"] = pd.to_datetime(covid["Test_date"], format="%d-%m-%Y")

symptom_cols = ["Cough_symptoms", "Fever", "Sore_throat", "Shortness_of_breath", "Headache"]
any_symptom = covid[symptom_cols].astype(str).eq("True").any(axis=1)
is_positive = covid["Corona"] == "positive"
week = covid["Test_date"].dt.to_period("W").rename("week")

pd.DataFrame(
    {
        "tests": covid.groupby(week).size(),
        "positive share": is_positive.groupby(week).mean(),
        "share missing age": covid["Age_60_above"].isna().groupby(week).mean(),
        "share missing sex": covid["Sex"].isna().groupby(week).mean(),
        "positives with any symptom": any_symptom[is_positive].groupby(week[is_positive]).mean(),
    }
)

# %%
complete = covid.dropna()
dates_with_age = covid.loc[covid["Age_60_above"].notna(), "Test_date"]
print(f"positive share, all tests:             {is_positive.mean():.1%}")
print(f"positive share, tests with no gaps:    {(complete['Corona'] == 'positive').mean():.1%}")
print(f"tests that dropping incomplete rows would remove: {1 - len(complete) / len(covid):.0%}")
print(f"age recorded only from {dates_with_age.min():%d %b} to {dates_with_age.max():%d %b}")

# %% [markdown]
# Three things change over the weeks.
#
# * The positive share falls in the last weeks.
# * Age is missing for whole stretches of dates, not for particular people. So "age
#   unknown" mostly tells you the test date.
# * The share of positives who report any symptom falls too. This suggests symptoms
#   were recorded less fully for later tests.
#
# Dropping incomplete rows would remove half the tests and raise the positive share.
# It would also remove whole weeks, including the most recent ones. Every precision
# figure would then describe a filtered stretch of time, not the people who get tested.
#
# Keep the rows instead. Give sex an explicit "unknown" level: a 0/1 column that says
# the answer is missing. Leave age out of the model. It is missing for every test in the
# last weeks, so a screen used on new tests could not rely on it.
#
# Every remaining column has two values, so each becomes 0 or 1. `Known_contact` is
# reduced to "any known exposure" versus "other". Known exposure means travel abroad or
# contact with a confirmed case.

# %%
n_before = len(covid)
covid = covid.dropna(subset=symptom_cols).copy()
print(f"tests dropped for a missing symptom: {n_before - len(covid):,}")

# The raw data mixes text and True/False values, so map every form to 1.0 or 0.0
binary_map = {
    "True": 1.0, "False": 0.0,
    True: 1.0, False: 0.0,
    "male": 1.0, "female": 0.0,
    "Yes": 1.0, "No": 0.0,
    "positive": 1.0, "negative": 0.0,
    "Abroad": 1.0, "Contact with confirmed": 1.0, "Other": 0.0,
}  # fmt: skip

binary_columns = symptom_cols + ["Sex", "Corona", "Known_contact"]

for column in binary_columns:
    covid[column] = covid[column].map(binary_map).astype("float64")

# A missing sex becomes its own 0/1 "unknown" column
covid["Sex_unknown"] = covid["Sex"].isna().astype("float64")
covid["Sex"] = covid["Sex"].fillna(0.0)

print(f"{len(covid):,} tests after cleaning")

# %% [markdown]
# ## Split by date
#
# Sort the tests by date. Train on the earliest 60% of tests. Use the next 20% as a
# validation set, to decide when to stop training, where to set the threshold, and which screen to keep. Hold
# back the last 20% as the test set. The cuts fall between
# days, so no day is split. The test set plays no part in training or in any choice.
# Every model below is scored on the validation weeks.
# Only the last section scores a model on the test weeks, once, for the chosen screen.

# %%
features = symptom_cols + ["Sex", "Sex_unknown", "Known_contact"]
validation_start = covid["Test_date"].quantile(0.6)
test_start = covid["Test_date"].quantile(0.8)
covid["period"] = np.select(
    [covid["Test_date"] < validation_start, covid["Test_date"] < test_start],
    ["train", "validation"],
    "test",
)
parts = {period: covid[covid["period"] == period] for period in ("train", "validation", "test")}
x_train, y_train = parts["train"][features], parts["train"]["Corona"]
x_val, y_val = parts["validation"][features], parts["validation"]["Corona"]
x_test, y_test = parts["test"][features], parts["test"]["Corona"]

positives = covid[covid["Corona"] == 1]
pd.DataFrame(
    {
        name: {
            "first date": part["Test_date"].min().strftime("%d %b"),
            "last date": part["Test_date"].max().strftime("%d %b"),
            "tests": len(part),
            "positive share": round(part["Corona"].mean(), 4),
            "positives with any symptom": round(
                positives.loc[positives["period"] == name, symptom_cols].max(axis=1).mean(), 4
            ),
        }
        for name, part in parts.items()
    }
).T

# %% [markdown]
# The validation and test weeks have a lower positive share than the training weeks.
# Fewer of their positives report any symptom. A model learns from the training weeks,
# so expect it to do worse on later weeks than a random split would suggest.

# %% [markdown]
# ## Explore the training weeks
#
# Everything in this section uses the training weeks only, so the later weeks shape no
# choice.

# %%
parts["train"]["Corona"].value_counts().rename(index={0.0: "negative", 1.0: "positive"})

# %%
# Positive rate among people with and without each feature, in the training weeks
rates = pd.DataFrame(
    {
        "share of tests with it": x_train.mean(),
        "positive rate if present": [y_train[x_train[feature] == 1].mean() for feature in features],
        "positive rate if absent": [y_train[x_train[feature] == 0].mean() for feature in features],
    }
)
rates

# %%
ax = rates[["positive rate if present", "positive rate if absent"]].plot.barh(
    figsize=(8, 5), color=sns.color_palette("colorblind")[:2]
)
ax.axvline(y_train.mean(), color="black", linestyle="--", linewidth=1)
ax.set_xlabel("Share of training tests that were positive (dashed line: overall)")
ax.set_title("Positive rate by feature", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

# %%
n_distinct = len(x_train.drop_duplicates())
print(f"distinct combinations of the {len(features)} features: {n_distinct}")

# %% [markdown]
# Sore throat, shortness of breath, and headache are rare (under 1% of training tests). But when
# they appear, the result is almost always positive. Be careful with that. Symptoms may
# have been recorded more fully for confirmed cases, which would produce the same
# pattern. Fever and a known exposure are far more common. They go with a positive rate
# several times higher. The strongest signals are rare, so no single feature works as a
# screen on its own.
#
# Every feature is 0 or 1, so only a few hundred distinct inputs exist. A model can do
# little more than give each combination its own positive rate.
#
# ## A plain network
#
# The network has one hidden layer of 128 units and one output. The hidden units use
# ReLU, a simple rule that passes positive values and zeroes out negatives. The output
# uses a sigmoid, which gives a probability between 0 and 1. You
# train with Adam (a standard optimizer) on binary cross-entropy (the standard loss for
# yes/no answers). Training runs for 10 epochs (full passes over the data), in batches
# of 100.

# %%
num_features = len(features)

model = build_dense_classifier(num_features, hidden=(128,), name="unweighted")

history = model.fit(
    x_train, y_train, validation_data=(x_val, y_val),
    epochs=settings.pick(2, 10), batch_size=100, verbose=0,
)  # fmt: skip
plot_history(history, "accuracy", title="Unweighted network: accuracy")
plt.show()


# %%
def screening_metrics(y_true, y_pred):
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "F1": f1_score(y_true, y_pred, zero_division=0),
    }


labels = ["Negative", "Positive"]
y_predicted = (predict_proba(model, x_val) >= 0.5).astype(int)
print(pd.Series(screening_metrics(y_val, y_predicted)).round(4).to_string())
confusion_heatmap(
    confusion_matrix(y_val, y_predicted), labels, title="Unweighted (validation weeks)"
)
plt.show()

# %% [markdown]
# On the validation weeks, accuracy is high, but the confusion matrix shows the problem. The
# [confusion matrix](../../../docs/glossary.md#scores-for-predicting-categories) is a table of right and wrong answers by class. Far more
# positives are missed (false negatives) than healthy people flagged (false positives).
# For a screen, that is the wrong way around.
#
# ## Weighting the rare class
#
# These are [class weights](../../../docs/glossary.md#scores-for-predicting-categories). Each class gets the weight
# `n_samples / (n_classes * freq)`, worked out on the
# training labels. So the positive weight is the negative weight times the ratio of
# negatives to positives. Missing one positive then costs as much as misclassifying
# many negatives. Overall, the two classes count equally.

# %%
n_classes = 2  # positive or negative
n_samples = len(y_train)

n_negative = sum(y_train == 0)
n_positive = sum(y_train == 1)

class_weights = {
    0: n_samples / (n_classes * n_negative),
    1: n_samples / (n_classes * n_positive),
}
print({label: round(weight, 3) for label, weight in class_weights.items()})
assert class_weights == balanced_class_weights(y_train.astype(int))

# %% [markdown]
# Train a fresh network of the same shape with these weights. It runs for up to 20
# epochs in batches of 64. [Early stopping](../../../docs/glossary.md#fitting) watches the validation loss, the
# error score on the validation weeks. It stops when that stops improving, then
# restores the weights from the best epoch. That guards against [overfitting](../../../docs/glossary.md#fitting):
# learning the training weeks by heart and doing worse on new tests. The plain network
# ran 10 epochs in batches of 100 with no early stopping, so the two networks differ in
# more than the weights.

# %%
callback = early_stopping(monitor="val_loss", patience=5, restore_best_weights=True)

weighted_model = build_dense_classifier(num_features, hidden=(128,), name="class_weighted")

history = weighted_model.fit(
    x_train, y_train,
    validation_data=(x_val, y_val),
    epochs=settings.pick(2, 20),
    batch_size=64,
    class_weight=class_weights,
    callbacks=[callback],
    verbose=0,
)  # fmt: skip
print(f"trained {epochs_run(history)} epochs")
plot_history(history, "loss", title="Class-weighted network: loss")
plt.show()

# %%
y_predicted_weighted = (predict_proba(weighted_model, x_val) >= 0.5).astype(int)
print(pd.Series(screening_metrics(y_val, y_predicted_weighted)).round(4).to_string())
confusion_heatmap(
    confusion_matrix(y_val, y_predicted_weighted),
    labels,
    title="Class-weighted (validation weeks)",
)
plt.show()

# %%
# Who does the weighted network still miss on the validation weeks?
missed = x_val[(y_val == 1).to_numpy() & (y_predicted_weighted == 0)]
print(f"positives the weighted network misses: {len(missed):,}")
print(
    f"missed positives with no reported symptom: {(missed[symptom_cols].sum(axis=1) == 0).mean():.1%}"
)
print(f"missed positives with no known exposure:   {(missed['Known_contact'] == 0).mean():.1%}")

# %% [markdown]
# ### What a random split would have shown
#
# Many tutorials split rows at random instead of by date. Train the same weighted
# network that way and score it on its own random 20% of tests. Then compare it with
# the weighted network above on the validation weeks, the weeks right after its
# training weeks.

# %%
x_rest, x_test_random, y_rest, y_test_random = train_test_split(
    covid[features],
    covid["Corona"],
    test_size=0.2,
    stratify=covid["Corona"],
    random_state=settings.SEED,
)
x_train_random, x_val_random, y_train_random, y_val_random = train_test_split(
    x_rest, y_rest, test_size=0.2, stratify=y_rest, random_state=settings.SEED
)
set_seed(settings.SEED)
random_model = build_dense_classifier(num_features, hidden=(128,), name="random_split")
random_model.fit(
    x_train_random, y_train_random,
    validation_data=(x_val_random, y_val_random),
    epochs=settings.pick(2, 20),
    batch_size=64,
    class_weight=balanced_class_weights(y_train_random.astype(int)),
    callbacks=[early_stopping(monitor="val_loss", patience=5, restore_best_weights=True)],
    verbose=0,
)  # fmt: skip
y_predicted_random = (predict_proba(random_model, x_test_random) >= 0.5).astype(int)
pd.DataFrame(
    {
        "random split (random hold-out)": {
            "scored rows": len(y_test_random),
            "positive share": y_test_random.mean(),
            **screening_metrics(y_test_random, y_predicted_random),
        },
        "date split (validation weeks)": {
            "scored rows": len(y_val),
            "positive share": y_val.mean(),
            **screening_metrics(y_val, y_predicted_weighted),
        },
    }
).T

# %% [markdown]
# ## Choose the threshold from a cost
#
# The 0.5 cut-off is a default, not a choice. Say instead what each error costs. Here
# a missed positive counts as much as 10 false alarms. That is an assumption: change
# `MISS_COST` to match your setting. For each model, try thresholds on the validation
# set and keep the one with the lowest total cost.
# Then compare every candidate screen on the validation weeks, and keep the one with the lowest validation cost.
#
# Two simple baselines go into the same comparison. A
# [baseline](../../../docs/glossary.md#splitting-and-validation) is a plain method any model has to beat to
# be worth its cost:
#
# * a **lookup table**: the positive rate of each feature combination in the training
#   weeks (a combination never seen gets the overall training rate);
# * a **rule**: flag anyone with any symptom or a known exposure.

# %%
MISS_COST = 10  # one missed positive costs as much as this many false alarms

train_keys = x_train.astype(int).astype(str).agg("".join, axis=1)
lookup = y_train.groupby(train_keys.to_numpy()).mean()


def lookup_proba(rows):
    keys = rows.astype(int).astype(str).agg("".join, axis=1)
    return keys.map(lookup).fillna(y_train.mean()).to_numpy()


scorers = {
    "lookup table": lookup_proba,
    "unweighted": lambda rows: predict_proba(model, rows),
    "class-weighted": lambda rows: predict_proba(weighted_model, rows),
}
threshold_grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
chosen = {}
val_proba = {}
for name, scorer in scorers.items():
    val_proba[name] = scorer(x_val)
    table = threshold_table(y_val, val_proba[name], threshold_grid)
    table["cost"] = MISS_COST * table["fn"] + table["fp"]
    chosen[name] = table.loc[table["cost"].idxmin(), "threshold"]
pd.Series(chosen, name="threshold chosen on validation")

# %% [markdown]
# ### Compare the candidate screens on the validation weeks
#
# Seven candidate screens go into the comparison: the two baselines, each network at 0.5, and each scored model at its chosen threshold.
# The screen with the lowest validation cost is the one you keep.
# The chosen thresholds were tuned on these same weeks, so their validation costs are a little optimistic next to the fixed ones.

# %%
# Each screen: which score it uses (None for the fixed rules) and its threshold
screens = {
    "always negative": (None, None),
    "rule: any symptom or known exposure": ("rule", None),
    f"lookup table, threshold {chosen['lookup table']:.2f}": ("lookup table", chosen["lookup table"]),
    "unweighted, threshold 0.5": ("unweighted", 0.5),
    "class-weighted, threshold 0.5": ("class-weighted", 0.5),
    f"unweighted, threshold {chosen['unweighted']:.2f}": ("unweighted", chosen["unweighted"]),
    f"class-weighted, threshold {chosen['class-weighted']:.2f}": (
        "class-weighted", chosen["class-weighted"]
    ),
}  # fmt: skip


def screen_flags(rows, proba, source, threshold):
    """Return 0/1 flags for one screen on ``rows``, given each model's scores ``proba``."""
    if source is None:
        return np.zeros(len(rows), dtype=int)
    if source == "rule":
        flags = (rows[symptom_cols].sum(axis=1) > 0) | (rows["Known_contact"] == 1)
        return flags.astype(int).to_numpy()
    return (proba[source] >= threshold).astype(int)


def cost_table(y_true, predictions):
    """Screening scores, misses, false alarms, and cost for each screen's flags."""
    table = pd.DataFrame(
        {name: screening_metrics(y_true, predicted) for name, predicted in predictions.items()}
    ).T
    for name, predicted in predictions.items():
        _, false_alarms, missed_positives, _ = confusion_matrix(
            y_true, predicted, labels=[0, 1]
        ).ravel()
        table.loc[name, "missed positives"] = missed_positives
        table.loc[name, "false alarms"] = false_alarms
        table.loc[name, "cost"] = MISS_COST * missed_positives + false_alarms
    return table.astype({"missed positives": int, "false alarms": int, "cost": int})


val_comparison = cost_table(
    y_val, {name: screen_flags(x_val, val_proba, *spec) for name, spec in screens.items()}
)
chosen_screen = val_comparison["cost"].idxmin()
print(f"validation positive share: {y_val.mean():.1%}")
print(f"chosen screen (lowest validation cost): {chosen_screen}")
val_comparison


# %%
# ROC AUC (area under the receiver operating characteristic curve) is the chance that
# a random positive scores above a random negative. It judges ranking over all thresholds.
# Spearman correlation says how alike two scores order the validation rows (1 = same order).
def safe_auc(y_true, scores):
    """ROC AUC, or NaN when only one class is present (possible in FAST mode)."""
    return roc_auc_score(y_true, scores) if y_true.nunique() == 2 else float("nan")


pd.DataFrame(
    {
        "validation ROC AUC": {name: safe_auc(y_val, proba) for name, proba in val_proba.items()},
        "Spearman with class-weighted": {
            name: spearmanr(proba, val_proba["class-weighted"]).statistic
            for name, proba in val_proba.items()
        },
    }
)

# %% [markdown]
# ### Score the chosen screen on the test weeks, once
#
# The choice is made.
# Now score the chosen screen, next to the always-negative baseline, on the test weeks.
# The test weeks drift from the validation weeks: positives are rarer and fewer report a symptom.
# So the validation ranking guides the choice, and the test score confirms it or does not.

# %%
test_proba = {
    "lookup table": lookup_proba(x_test),
    "unweighted": predict_proba(model, x_test),
    "class-weighted": predict_proba(weighted_model, x_test),
}
test_comparison = cost_table(
    y_test,
    {
        name: screen_flags(x_test, test_proba, *screens[name])
        for name in dict.fromkeys([chosen_screen, "always negative"])
    },
)
print(f"test positive share: {y_test.mean():.1%}")
chosen_source = screens[chosen_screen][0]
if chosen_source in test_proba:
    print(f"chosen screen, test ROC AUC: {safe_auc(y_test, test_proba[chosen_source]):.4f}")
test_comparison

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
# Models train on tests from 11 March to 15 April. Test figures use 22 to 30 April.
#
# * **The data changed over time.** The positive share is 7.5% in the training weeks and
#   2.1% in the test weeks, and positives who report any symptom fall from 70.0% to
#   30.1%. This suggests symptom recording changed during the period. The lower recall
#   on later weeks goes with that change.
# * **A random split looks far better than it is.** Split at random, the weighted
#   network catches 83.4% of positives (precision 23.9%) on its own random hold-out.
#   Trained on earlier weeks, it catches 70.1% (precision 11.7%) on the validation weeks
#   that follow. A real screen always works on future tests, so the date split is the
#   honest one. Precision falls partly because positives are rarer in later weeks, so
#   compare recall.
# * **Missing age marks dates, not people.** Age is recorded only from 17 March to 14
#   April. Dropping incomplete rows would remove 50% of tests and raise the positive
#   share from 5.4% to 7.8%. So the model leaves age out and keeps the rows.
# * **Accuracy hides the misses.** Always saying "negative" scores 97.3% accuracy on the
#   validation weeks, and the unweighted network scores 97.3% too. But the network
#   misses 1,404 of the 1,414 positive tests.
# * **Class weights swap one error for the other.** With weights of 0.54 (negative) and
#   6.69 (positive), validation recall at threshold 0.5 rises from 0.71% to 70.1%.
#   Missed positives fall from 1,404 to 423. The price is 7,505 false alarms, against
#   29 for the unweighted network. Precision is 11.7%, so about 12 in 100 people
#   flagged are infected.
# * **Every choice rests on the validation weeks.** Validation figures use
#   16 Apr to 21 Apr, where the positive share is 2.7%.
#   The test weeks drift from them, so the validation ranking guides the choice and the
#   test score confirms it or does not.
# * **A threshold chosen from a cost beats the 0.5 default.** With a miss costing as
#   much as 10 false alarms, total validation cost is 10,640 for the weighted network
#   at its chosen threshold, against 11,735 at 0.5 and 14,140 for always saying "negative".
#   The thresholds chosen on validation data are 0.10 (unweighted) and 0.58 (weighted).
#   Changing the threshold of the plain network does this without retraining.
# * **The network ranks people no better than a lookup table.** The features allow only
#   187 distinct inputs, and a table of positive rates per input has validation ROC AUC
#   0.809, against 0.810 for the weighted network and 0.5 for guessing. Their rankings
#   have Spearman correlation 0.9998, so they put the validation rows in almost the same
#   order.
# * **The unweighted network at threshold 0.10 has the lowest validation cost.** Its validation cost is 10,640.
#   The weighted network at 0.58 ties it: both flag the same validation rows, with the same recall and precision.
#   The next best screen, the lookup table, costs 10,681, so the margin is small.
#   The tie is broken by table order, which lists the unweighted network first.
#   On the test weeks the two networks may flag different rows, so treat them as equals.
# * **Scored once on the test weeks, the chosen screen costs 9,940.** That is against 12,840 for
#   always saying "negative", with recall 56.3% and precision 14.3%.
#   Its validation recall is 61.1%, so it catches fewer positives on the later weeks, as the drift suggests.
# * **A plain rule catches many positives, at a low precision.** On the validation weeks, the rule "any
#   symptom or known exposure" catches 72.7% of positives with 10.8% precision. It also
#   raises 8,525 false alarms, so it sends many healthy
#   people for a second test.
# * **The misses are people the features cannot describe.** Of the 423 validation-week
#   positives the weighted network misses at 0.5, 91.3% reported no symptom and 100.0%
#   had no known exposure.
#   To catch them you need more information, not a different network.
#
# ## Reuse
#
# * Template: `templates/04-classification/keras_tabular_classifier.py` (set
#   `CLASS_WEIGHTS` to `"balanced"`)
# * Functions: `dskit.deep.training.balanced_class_weights`, `early_stopping`,
#   `plot_history`, `epochs_run`; `dskit.deep.keras_tabular.build_dense_classifier`,
#   `predict_proba`; `dskit.tabular.thresholds.threshold_table`;
#   `dskit.eda.plots.confusion_heatmap`.
