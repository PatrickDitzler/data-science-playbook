# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Keras classifier for tabular data template
#
# Can a small [neural network](../../docs/glossary.md#patterns-time-and-text) predict a
# yes/no outcome from a table? A neural network is layers of simple units that each
# weigh their inputs. Training nudges the weights, a small batch of rows at a time, to
# cut the errors.
#
# On tables, tree models such as [gradient boosting](../../docs/glossary.md#fitting)
# often do as well or better. So fit one of those first (`binary_classification`). This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. Use it when you want to compare, or when the network is part of a
# larger system.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your file, the column to predict, its "yes" value, and the input
# columns. Then run every cell from the top. The demo predicts which Titanic passengers
# survived, the same data as `binary_classification`. So you can compare the two
# templates' test [ROC AUC](../../docs/glossary.md#scores-for-predicting-categories)
# directly. The test table also shows the
# [baseline](../../docs/glossary.md#splitting-and-validation): a dummy that gives every
# row the most common answer.
#
# The steps:
# 1. Split the rows into
#    [training, validation](../../docs/glossary.md#splitting-and-validation), and
#    [test sets](../../docs/glossary.md#splitting-and-validation). Validation rows watch
#    training. Test rows stay unseen until the final score.
# 2. Prepare the columns, learning the preparation from the training rows only. Numbers
#    are put on one scale. Text columns become 0/1 columns.
#    [PCA](../../docs/glossary.md#patterns-time-and-text) (principal component analysis)
#    can shrink many inputs into fewer combined ones.
# 3. Train the network. [Early stopping](../../docs/glossary.md#fitting) ends training
#    once the validation score stops improving, before the network starts to memorize
#    the training rows ([overfitting](../../docs/glossary.md#fitting)).
#    [Class weights](../../docs/glossary.md#scores-for-predicting-categories) can make
#    rare cases count for more.
# 4. Choose a [threshold](../../docs/glossary.md#scores-for-predicting-categories) on
#    the validation rows, the probability at or above which the model says "yes".
# 5. Score the model on the test set.
# 6. Save the model, load it again, and check that it gives the same answers.
#
# [Worked examples](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/04-classification/mushroom-safety/` and
# `examples/04-classification/symptom-screening/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
from dskit.extras import require

require("deep")

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "titanic",
    # The yes/no column to predict.
    "TARGET": "survived",
    # The value in TARGET that means "yes" (class 1). Here 1 means the passenger
    # survived.
    "POSITIVE_LABEL": 1,
    # Number columns to use as inputs. Use [] if you have none.
    "NUMERIC": ["age", "sibsp", "parch", "fare"],
    # Text columns to use as inputs.
    "CATEGORICAL": ["sex", "embarked", "who", "class"],
    # The network's hidden layers, as the number of units in each. [64] is one layer
    # of 64. Add layers, such as [64, 32], only if a simpler network falls short.
    "HIDDEN": [64],
    # Dropout switches off this share of units at random while training, which helps
    # stop the network memorizing the training rows. Try 0.2 if the validation loss
    # rises while the training loss keeps falling. 0 means none.
    "DROPOUT": 0.0,
    # Set to a share such as 0.95 to shrink the inputs with PCA first, keeping 95% of
    # the variation. Try it when you have hundreds of input columns. None skips it.
    "PCA_VARIANCE": None,
    # Set to "balanced" to make the rarer answer count for more. Use it when "yes" is
    # rare.
    "CLASS_WEIGHTS": None,
    # The model says "yes" when its probability is at least this. None picks the
    # threshold with the best F1 on the validation rows, so one run chooses it and then
    # uses the test set once. To choose by hand, set a number such as 0.3 before your
    # first run: lower catches more "yes" cases, at the cost of more false alarms. A
    # test score you saw before changing this no longer counts as a clean test.
    "THRESHOLD": None,
    # The most passes over the training data (epochs). Early stopping can end sooner.
    "EPOCHS": 50,
    # How many rows the network sees before each update. 32 is a common default.
    "BATCH_SIZE": 32,
    # The share of rows kept aside for the final test (0.2 = 20%).
    "TEST_SIZE": 0.2,
    # The share of the remaining rows used for validation, to watch training and set
    # the threshold.
    "VAL_SIZE": 0.2,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 50_000,
    # "auto" uses a GPU if TensorFlow can (not on native Windows), else the CPU.
    # "cpu" or "gpu" forces one. The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
}

# %%
from dskit import device

DEVICE = device.pick(CONFIG["DEVICE"], "keras")  # before TensorFlow loads

import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from sklearn.decomposition import PCA
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.deep.keras_tabular import (
    build_dense_classifier,
    predict_proba,
    save_and_reload,
    summary_frame,
    to_dense,
)
from dskit.deep.training import (
    balanced_class_weights,
    early_stopping,
    epochs_run,
    plot_history,
    set_seed,
)
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.metrics import classification_summary
from dskit.tabular.pipelines import build_preprocessor
from dskit.tabular.thresholds import best_threshold, threshold_table

set_seed(settings.SEED)
df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

features = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]
X = df[features]
y = (df[CONFIG["TARGET"]] == CONFIG["POSITIVE_LABEL"]).astype(int)
if y.min() == y.max():  # a wrong POSITIVE_LABEL makes every row "no"
    answers = df[CONFIG["TARGET"]].unique()[:10].tolist()
    raise ValueError(f"Every row has the same answer. Set POSITIVE_LABEL to one of {answers}.")

X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], stratify=y, random_state=settings.SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=CONFIG["VAL_SIZE"], stratify=y_rest, random_state=settings.SEED
)
print(f"{len(df):,} rows; train {len(X_train):,}, validation {len(X_val):,}, test {len(X_test):,}")
print(f"share of class 1 ({CONFIG['POSITIVE_LABEL']!r}) in train: {y_train.mean():.3f}")

# %% [markdown]
# ## Preprocess
#
# The preparation is learned from the training rows only, then applied to the
# validation and test rows. This keeps the test rows unseen.

# %%
steps = [("prep", build_preprocessor(CONFIG["NUMERIC"], CONFIG["CATEGORICAL"]))]
if CONFIG["PCA_VARIANCE"]:
    steps.append(("pca", PCA(n_components=CONFIG["PCA_VARIANCE"], random_state=settings.SEED)))
preprocess = Pipeline(steps)

train_inputs = to_dense(preprocess.fit_transform(X_train))
val_inputs = to_dense(preprocess.transform(X_val))
test_inputs = to_dense(preprocess.transform(X_test))
print(f"{X.shape[1]} columns -> {train_inputs.shape[1]} model inputs")

# %% [markdown]
# ## Train
#
# [Loss](../../docs/glossary.md#fitting) is the network's error score while it learns:
# lower is better. In the charts, training and validation lines that stay close are a
# good sign. A validation line that turns upward means the network is memorizing the
# training rows.

# %%
model = build_dense_classifier(train_inputs.shape[1], CONFIG["HIDDEN"], dropout=CONFIG["DROPOUT"])
class_weight = None
if CONFIG["CLASS_WEIGHTS"] == "balanced":
    class_weight = balanced_class_weights(y_train)
print("class weights:", class_weight)

history = model.fit(
    train_inputs, y_train.to_numpy(),
    validation_data=(val_inputs, y_val.to_numpy()),
    epochs=settings.pick(2, CONFIG["EPOCHS"]), batch_size=CONFIG["BATCH_SIZE"],
    class_weight=class_weight, callbacks=[early_stopping(patience=5)], verbose=0,
)  # fmt: skip
print(f"trained {epochs_run(history)} epochs")
summary_frame(model)

# %%
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
plot_history(history, "loss", ax=axes[0])
plot_history(history, "accuracy", ax=axes[1])
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Choose a threshold on the validation rows
#
# This table shows how the two kinds of error change with the threshold. It uses the
# validation rows, so the test rows stay unseen. With `THRESHOLD` left at `None`, the
# template takes the threshold with the best F1 on these rows.

# %%
val_probabilities = predict_proba(model, val_inputs)
threshold = CONFIG["THRESHOLD"]
if threshold is None:
    threshold = float(best_threshold(threshold_table(y_val, val_probabilities), "f1")["threshold"])
print(f"threshold for the test set: {threshold:.2f}")
sweep = threshold_table(y_val, val_probabilities, [0.1, 0.3, 0.5, 0.7, 0.9])
sweep[["threshold", "fn", "fp", "precision", "recall"]].rename(
    columns={"fn": "missed class 1", "fp": "false alarms"}
)

# %% [markdown]
# ## Evaluate on the test set
#
# Score the test rows once, with the threshold chosen above. ROC AUC says how well
# the scores rank "yes" above "no": 0.5 is guessing, 1 is perfect. In the report, recall
# is the share of real cases found. Precision is the share of flags that are right. F1
# balances the two. The first row of the table is the baseline, and its recall is in
# the `sensitivity` column.

# %%
test_probabilities = predict_proba(model, test_inputs)
y_pred = (test_probabilities >= threshold).astype(int)
labels = [f"not {CONFIG['POSITIVE_LABEL']}", str(CONFIG["POSITIVE_LABEL"])]
# The baseline: always give the most common answer in the training rows.
dummy = DummyClassifier(strategy="prior").fit(train_inputs, y_train)
dummy_probabilities = dummy.predict_proba(test_inputs)[:, 1]
display(
    pd.DataFrame(
        {
            "dummy (most common answer)": {
                **classification_summary(y_test, dummy.predict(test_inputs)),
                "ROC AUC": roc_auc_score(y_test, dummy_probabilities),
            },
            f"network (t = {threshold:.2f})": {
                **classification_summary(y_test, y_pred),
                "ROC AUC": roc_auc_score(y_test, test_probabilities),
            },
        }
    ).T.round(4)
)
print(f"ROC AUC: {roc_auc_score(y_test, test_probabilities):.4f}  (threshold {threshold:.2f})")
print(classification_report(y_test, y_pred, target_names=labels, digits=4, zero_division=0))
confusion_heatmap(confusion_matrix(y_test, y_pred), labels, title="Test set")
plt.show()

# %% [markdown]
# ## Save and reload
#
# This saves to a temporary folder. To keep the model, pass a path ending in `.keras`
# under `data/processed/`. Save the fitted `preprocess` pipeline next to it, because the
# model needs its inputs prepared the same way. Never commit model files.

# %%
_, max_difference = save_and_reload(model, test_inputs)
print(f"largest prediction difference after reload: {max_difference:.2e}")
