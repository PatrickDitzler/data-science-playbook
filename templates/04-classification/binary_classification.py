# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Binary classification template
#
# Which cases will turn out "yes": the customer who leaves, the claim that is fraud, the
# patient who needs a follow-up? A model gives each case a score. You choose the
# [threshold](../../docs/glossary.md#scores-for-predicting-categories), the score at or
# above which it says "yes". That choice sets how many cases it misses and how many
# false alarms it raises. This [template](../../docs/glossary.md#data-and-set-up) is a
# notebook you copy and point at your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your file, the column to predict, its "yes" value, and the input
# columns. Then run every cell from the top. The demo predicts which Titanic passengers
# survived.
#
# The steps:
# 1. Set aside a [test set](../../docs/glossary.md#splitting-and-validation), rows kept
#    unseen until the final score. It keeps the same share of "yes" cases as the rest.
# 2. Look at the training data and prepare each column type for the models.
# 3. Compare models by
#    [ROC AUC](../../docs/glossary.md#scores-for-predicting-categories), using
#    [cross-validation](../../docs/glossary.md#splitting-and-validation) (fitting and
#    scoring on several slices of the training data). The "dummy" model always guesses
#    the most common answer. It is the
#    [baseline](../../docs/glossary.md#splitting-and-validation) every real model must
#    beat.
# 4. Try a grid of thresholds on predictions for rows left out of training
#    ([out-of-fold predictions](../../docs/glossary.md#splitting-and-validation)), and
#    pick one.
# 5. Score the model on the test set, at the default threshold of 0.5 and at yours.
#
# To see why the model decides as it does, use the `explain_a_model` template next.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/04-classification/income-threshold/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "titanic",
    # The yes/no column to predict.
    "TARGET": "survived",
    # The value in TARGET that means "yes", the case you want to find.
    "POSITIVE_LABEL": 1,
    # Number columns to use as inputs.
    "NUMERIC": ["age", "sibsp", "parch", "fare"],
    # Text columns whose values have no order, such as sex or port.
    "CATEGORICAL": ["sex", "embarked", "who"],
    # Text columns whose values have an order, with the values listed from low to high.
    "ORDINAL": {"class": ["Third", "Second", "First"]},
    # The models to compare. Choose any of: dummy, logistic, tree, svc, random_forest,
    # hist_gb, xgboost, lightgbm. "tree" is one decision tree. random_forest, hist_gb,
    # xgboost, and lightgbm combine many trees. svc is a support vector machine. Keep
    # "dummy" as the baseline. Drop slow ones (svc, random_forest) if a run takes too
    # long.
    "MODELS": ["dummy", "logistic", "random_forest", "hist_gb"],
    # How to pick the threshold.
    # ("f1", None) picks the best F1. F1 balances recall (the share of real "yes" cases
    # found) and precision (the share of "yes" flags that are right).
    # ("recall", 0.8) makes sure the model finds at least 80% of real "yes" cases,
    # with as few false alarms as possible. Use it when a miss is costly.
    "THRESHOLD_RULE": ("f1", None),
    # The share of rows kept aside for the final test (0.2 = 20%). Raise it to 0.3 if
    # you have under about 100 "yes" cases, so the test score is steadier.
    "TEST_SIZE": 0.2,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from sklearn.model_selection import cross_val_predict, train_test_split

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
from dskit.tabular.model_selection import classifiers, compare_models
from dskit.tabular.pipelines import build_preprocessor, make_pipeline
from dskit.tabular.thresholds import (
    best_threshold,
    precision_recall_plot,
    ranking_scores,
    roc_plot,
    sweep_plot,
    threshold_for_recall,
    threshold_table,
)

df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
if "dummy" not in CONFIG["MODELS"]:
    raise ValueError("Include dummy in MODELS to measure the gain over the baseline.")
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

ordinal_columns = list(CONFIG["ORDINAL"])
features = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"] + ordinal_columns
X = df[features]
y = to_binary(df[CONFIG["TARGET"]], CONFIG["POSITIVE_LABEL"])
if y.min() == y.max():  # a wrong POSITIVE_LABEL makes every row "no"
    answers = df[CONFIG["TARGET"]].unique()[:10].tolist()
    raise ValueError(f"Every row has the same answer. Set POSITIVE_LABEL to one of {answers}.")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], stratify=y, random_state=settings.SEED
)
print(f"{len(df):,} rows; train {len(X_train):,}, test {len(X_test):,}; "
      f"positive rate {y.mean():.3f}")  # fmt: skip

# %% [markdown]
# ## Explore the training set

# %%
train_rows = X_train.assign(target=y_train)
train_rows.describe(include="all").T

# %%
# Share of "yes" cases for each value of each text column.
for column in CONFIG["CATEGORICAL"] + ordinal_columns:
    display(train_rows.groupby(column, observed=True)["target"].agg(["mean", "size"]).round(3))

# %% [markdown]
# ## Compare models
#
# First place sets which model to try. A small gap compared with the variation
# between folds gives little reason to expect that order on new data.
#
# ROC AUC measures how well a model ranks "yes" cases above "no" cases. It is 0.5 for
# guessing and 1 for perfect. Take one "yes" and one "no" case at random. With ROC AUC
# 0.85, the model scores the "yes" higher 85 times in 100. Choosing a threshold relies
# on that ranking. The `std` column shows how much the score moves between slices.

# %%
preprocessor = build_preprocessor(
    CONFIG["NUMERIC"],
    CONFIG["CATEGORICAL"],
    ordinal_columns,
    ordinal_categories=[CONFIG["ORDINAL"][column] for column in ordinal_columns] or "auto",
)
models = classifiers(CONFIG["MODELS"])
comparison = compare_models(models, X_train, y_train, preprocessor, scoring="roc_auc")
comparison

# %% [markdown]
# ## Choose the threshold on out-of-fold probabilities
#
# The best model's predictions here come from rows it did not train on. So the threshold
# is chosen without touching the test set. In the table, `fpr` (false positive rate) is
# the share of real "no" cases wrongly flagged "yes".

# %%
real_models = [name for name in comparison.index if name != "dummy"]
if not real_models:
    raise ValueError(
        "MODELS holds only the dummy, so there is no model to choose. "
        "Add a real model to MODELS, such as 'logistic'."
    )
best_name = real_models[0]  # the comparison lists the best model first
pipeline = make_pipeline(preprocessor, models[best_name])
out_of_fold = cross_val_predict(
    pipeline, X_train, y_train, cv=settings.CV_FOLDS, method="predict_proba"
)[:, 1]

sweep = threshold_table(y_train, out_of_fold)
rule, recall_target = CONFIG["THRESHOLD_RULE"]
if rule == "f1":
    chosen = best_threshold(sweep, "f1")
elif rule == "recall" and recall_target is not None:
    chosen = threshold_for_recall(sweep, recall_target)
else:
    raise ValueError(
        f"THRESHOLD_RULE is {CONFIG['THRESHOLD_RULE']!r}, which is not a rule this template knows. "
        "Use ('f1', None), or ('recall', 0.8) with the recall you need."
    )
threshold = float(chosen["threshold"])
print(f"model: {best_name}; chosen threshold {threshold:.2f} by rule {rule!r}")

sweep_plot(sweep, marker=threshold, title=f"{best_name}: metrics by threshold (out-of-fold)")
plt.show()
sweep.set_index("threshold")[["precision", "recall", "f1", "fpr", "accuracy"]].round(3)

# %% [markdown]
# ## Evaluate on the test set
#
# Read each score as a count.
# [Recall](../../docs/glossary.md#scores-for-predicting-categories) (also called
# sensitivity) 0.70 means the model finds 70 of every 100 real "yes" cases. Specificity
# is the same for "no" cases. Average precision
# ([PR-AUC](../../docs/glossary.md#scores-for-predicting-categories)) sums up precision
# across all recall levels in one number (the middle chart below). Guessing scores the
# share of "yes" cases (`positive_rate`), and perfect scores 1. The
# [confusion matrix](../../docs/glossary.md#scores-for-predicting-categories) counts
# right and wrong answers of each kind. The first row of the table is the baseline: the
# dummy, which gives every row the most common answer.

# %%
pipeline.fit(X_train, y_train)
test_probabilities = pipeline.predict_proba(X_test)[:, 1]
dummy = make_pipeline(preprocessor, classifiers(["dummy"])["dummy"]).fit(X_train, y_train)

test_scores = pd.DataFrame(
    {
        "dummy (most common answer)": classification_summary(y_test, dummy.predict(X_test)),
        "t = 0.50": classification_summary(y_test, apply_threshold(test_probabilities, 0.5)),
        f"t = {threshold:.2f} (chosen)": classification_summary(
            y_test, apply_threshold(test_probabilities, threshold)
        ),
    }
).T
print(ranking_scores(y_test, test_probabilities))
test_scores

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
roc_plot({best_name: test_probabilities}, y_true=y_test, title="ROC (test)", ax=axes[0])
precision_recall_plot({best_name: test_probabilities}, y_true=y_test,
                      title="Precision-recall (test)", ax=axes[1])  # fmt: skip
confusion_heatmap(confusion_array(y_test, apply_threshold(test_probabilities, threshold)),
                  title=f"Test, t = {threshold:.2f}", ax=axes[2])  # fmt: skip
plt.tight_layout()
plt.show()
