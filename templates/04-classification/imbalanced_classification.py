# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Imbalanced classification template
#
# How do you find a case that is rare, such as fraud or a serious illness? If only 5 in
# 100 rows are "yes", a model that always says "no" is 95% accurate and finds nothing.
# This is called [class imbalance](../../docs/glossary.md#data-and-set-up). This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It tries four fixes for each model you choose. Then it shows which one
# finds the rare cases at a cost you can accept:
# - Do nothing.
# - Lower the [threshold](../../docs/glossary.md#scores-for-predicting-categories) to
#   the share of "yes" cases in the training data. The threshold is the score at or
#   above which the model says "yes".
# - [Oversample](../../docs/glossary.md#scores-for-predicting-categories): copy "yes"
#   rows until both answers are equally common.
# - [Class weights](../../docs/glossary.md#scores-for-predicting-categories): tell the
#   model that each "yes" row counts for more.
#
# Oversampling and class weights push the scores up, so they no longer match real rates
# (see [calibration](../../docs/glossary.md#scores-for-predicting-categories)). Lowering
# the threshold gives much the same trade-off and keeps the scores on the real scale. So
# it is the default choice for the final check.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your file, the column to predict, its rare "yes" value, and the input
# columns. Then run every cell from the top. The fixes are scored on a
# [validation set](../../docs/glossary.md#splitting-and-validation), rows kept aside for
# choosing. The demo finds census respondents earning over 50K. At about 24% they are
# not very rare, but the fixes work the same way.
#
# The steps:
# 1. Split the rows 60% training, 20% validation, 20% test.
# 2. Check how rare the "yes" cases are.
# 3. Compare the fixes in one table and on ROC curves.
#    [Recall](../../docs/glossary.md#scores-for-predicting-categories), also called
#    sensitivity (the `sensitivity` column), is the share of real "yes" cases found.
#    Specificity is the share of real "no" cases left alone.
#    [Precision](../../docs/glossary.md#scores-for-predicting-categories) is the share
#    of flags that are right. AUC
#    ([ROC-AUC](../../docs/glossary.md#scores-for-predicting-categories), the area under
#    the ROC curve) says how well the scores rank "yes" above "no". 0.5 is guessing,
#    and 1 is perfect. Average precision (AP, also called
#    [PR-AUC](../../docs/glossary.md#scores-for-predicting-categories)) sums up
#    precision across all recall levels. Guessing scores the share of "yes" cases, so AP
#    suits rare cases.
# 4. Check your chosen model and fix once on the
#    [test set](../../docs/glossary.md#splitting-and-validation), rows kept unseen until
#    this last step.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/04-classification/insurance-claims-imbalance/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "adult_income",
    # The yes/no column to predict.
    "TARGET": "class",
    # The value in TARGET that means "yes", the rare case you want to find.
    "POSITIVE_LABEL": ">50K",
    # Number columns to use as inputs.
    "NUMERIC": ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
    # Text columns whose values have no order.
    "CATEGORICAL": ["workclass", "marital_status", "occupation", "relationship", "sex"],
    # Text columns whose values have an order, with the values listed from low to high.
    # Use {} if you have none.
    "ORDINAL": {},
    # The models to compare. They must support class weights, so choose from:
    # logistic, tree, svc, random_forest, hist_gb, lightgbm. Each one adds four fits.
    "MODELS": ["logistic", "hist_gb"],
    # What to check on the test set at the end. None checks the "lower threshold" fix
    # on the model with the best validation AP, so one run chooses and then uses the
    # test set once. To choose by hand, set a (model, fix) pair before your first run,
    # such as ("logistic", "class weights"). A test score you saw before changing this
    # no longer counts as a clean test.
    # The fix is one of: "none", "lower threshold", "oversample", or "class weights".
    "FINAL": None,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.metrics import (
    apply_threshold,
    classification_summary,
    confusion_array,
    to_binary,
)
from dskit.tabular.model_selection import classifiers
from dskit.tabular.pipelines import build_preprocessor, make_pipeline
from dskit.tabular.thresholds import roc_plot, upsample_minority

df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

ordinal_columns = list(CONFIG["ORDINAL"])
features = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"] + ordinal_columns
X = df[features]
y = pd.Series(to_binary(df[CONFIG["TARGET"]], CONFIG["POSITIVE_LABEL"]), index=df.index)
if y.min() == y.max():  # a wrong POSITIVE_LABEL makes every row "no"
    answers = df[CONFIG["TARGET"]].unique()[:10].tolist()
    raise ValueError(f"Every row has the same answer. Set POSITIVE_LABEL to one of {answers}.")

X_train, X_hold, y_train, y_hold = train_test_split(
    X, y, test_size=0.4, stratify=y, random_state=settings.SEED
)
X_val, X_test, y_val, y_test = train_test_split(
    X_hold, y_hold, test_size=0.5, stratify=y_hold, random_state=settings.SEED
)
print(f"train {len(X_train):,}, validation {len(X_val):,}, test {len(X_test):,}")
print(f"positive rate: {y_train.mean():.3f}")

# %% [markdown]
# ## Compare strategies on the validation set
#
# The "always negative" row is the
# [baseline](../../docs/glossary.md#splitting-and-validation). Its accuracy looks good,
# but its recall (the `sensitivity` column) is 0: it finds no "yes" cases at all. Pick
# the row whose mix of recall and precision fits the cost of a miss and of a false
# alarm.

# %%
preprocessor = build_preprocessor(
    CONFIG["NUMERIC"],
    CONFIG["CATEGORICAL"],
    ordinal_columns,
    ordinal_categories=[CONFIG["ORDINAL"][column] for column in ordinal_columns] or "auto",
)
X_oversampled, y_oversampled = upsample_minority(X_train, y_train, random_state=settings.SEED)
positive_rate = float(y_train.mean())


def fit_strategy(model, strategy):
    """A fitted pipeline and its decision threshold for one imbalance strategy."""
    model = clone(model)
    if strategy == "class weights":
        model.set_params(class_weight="balanced")
    pipeline = make_pipeline(clone(preprocessor), model)
    if strategy == "oversample":
        pipeline.fit(X_oversampled, y_oversampled)
    else:
        pipeline.fit(X_train, y_train)
    threshold = positive_rate if strategy == "lower threshold" else 0.5
    return pipeline, threshold


strategies = ["none", "lower threshold", "oversample", "class weights"]
fitted, validation_scores, val_curves, validation_ap = {}, {}, {}, {}
for model_name, model in classifiers(CONFIG["MODELS"]).items():
    for strategy in strategies:
        pipeline, threshold = fit_strategy(model, strategy)
        fitted[model_name, strategy] = (pipeline, threshold)
        probabilities = pipeline.predict_proba(X_val)[:, 1]
        val_curves[f"{model_name}, {strategy}"] = probabilities
        validation_ap[model_name, strategy] = average_precision_score(y_val, probabilities)
        validation_scores[f"{model_name}, {strategy} (t = {threshold:.2f})"] = {
            **classification_summary(y_val, apply_threshold(probabilities, threshold)),
            "AUC": roc_auc_score(y_val, probabilities),
            "AP": average_precision_score(y_val, probabilities),
        }

baseline = {**classification_summary(y_val, np.zeros(len(y_val), dtype=int)), "AUC": 0.5,
            "AP": float(y_val.mean())}  # fmt: skip
comparison = pd.DataFrame({"always negative": baseline, **validation_scores}).T
comparison[["accuracy", "sensitivity", "specificity", "precision", "AUC", "AP"]]

# %%
# A lowered threshold does not change the ranking, so its curve would repeat "none".
ranked_curves = {label: curve for label, curve in val_curves.items() if "threshold" not in label}
roc_plot(ranked_curves, y_true=y_val, title="ROC on the validation set")
plt.show()

# %% [markdown]
# ## Final check on the test set
#
# The [confusion matrix](../../docs/glossary.md#scores-for-predicting-categories) counts
# each kind of answer: "yes" cases found and missed, and "no" cases left alone and
# wrongly flagged. The first row of the table is the baseline, which never says "yes".
#
# With `FINAL` left at `None`, the check uses the lowered threshold, for the reason
# given at the top, on the model whose validation AP is highest.

# %%
final = CONFIG["FINAL"]
if final is None:
    best_model = max(CONFIG["MODELS"], key=lambda name: validation_ap[name, "lower threshold"])
    final = (best_model, "lower threshold")
if final not in fitted:
    raise ValueError(
        f"FINAL is {final!r}, which is not a (model, fix) pair from the validation table. "
        f"Use None, or a model from MODELS with one of {strategies}."
    )
pipeline, threshold = fitted[final]
test_probabilities = pipeline.predict_proba(X_test)[:, 1]
test_predicted = apply_threshold(test_probabilities, threshold)
confusion_heatmap(confusion_array(y_test, test_predicted), labels=["negative", "positive"],
                  title=f"Test: {', '.join(final)}")  # fmt: skip
plt.show()
pd.DataFrame(
    {
        "always negative": {
            **classification_summary(y_test, np.zeros(len(y_test), dtype=int)),
            "AUC": 0.5,
            "AP": float(y_test.mean()),
        },
        f"{', '.join(final)} (t = {threshold:.2f})": {
            **classification_summary(y_test, test_predicted),
            "AUC": roc_auc_score(y_test, test_probabilities),
            "AP": average_precision_score(y_test, test_probabilities),
        },
    }
).T
