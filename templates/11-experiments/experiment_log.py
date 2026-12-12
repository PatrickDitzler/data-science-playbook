# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Experiment log template
#
# You will rarely get a model right on the first try. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It runs several tries on one problem without fooling yourself:
# 1. Start with the simplest thing that could work, a
#    [baseline](../../docs/glossary.md#splitting-and-validation).
# 2. Change one thing per try, so you know what helped.
# 3. Write every try and its score to a table, the
#    [experiment log](../../docs/glossary.md#splitting-and-validation), including the
#    tries that did worse.
# 4. Choose on the [validation set](../../docs/glossary.md#splitting-and-validation),
#    rows held back from training.
# 5. Score the chosen try on the [test set](../../docs/glossary.md#splitting-and-validation)
#    once, at the end.
#
# Why the last step matters: each validation score is partly luck. Choose the best of
# many and you also choose the luckiest. So the best validation score flatters the
# chosen try, and only the untouched test set shows its real level. The notebook
# measures that gap.
#
# The idea of starting simple and changing one thing at a time follows Andrej Karpathy's
# [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
# (2019). It holds for any model, not only networks.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Write your own tries in `TRIES`. The demo
# predicts which Titanic passengers survived.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/11-experiments/experiment-log/`.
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
    # Number columns, and text columns, that the tries may use.
    "NUMERIC": ["age", "sibsp", "parch", "fare"],
    "CATEGORICAL": ["sex", "embarked", "class", "who"],
    # The tries, in order. Each changes one thing from an earlier one and says what.
    # "model": dummy (the baseline), logistic, tree, random_forest, or hist_gb.
    # "columns": "numeric" for number columns only, or "all".
    # "params": optional settings for the model, such as {"max_depth": 3}.
    "TRIES": [
        {"change": "baseline: always the most common answer", "model": "dummy", "columns": "all"},
        {
            "change": "logistic regression, number columns only",
            "model": "logistic",
            "columns": "numeric",
        },
        {"change": "add the text columns", "model": "logistic", "columns": "all"},
        {"change": "switch to one decision tree", "model": "tree", "columns": "all"},
        {"change": "switch to gradient boosting", "model": "hist_gb", "columns": "all"},
        {
            "change": "boosting with shallower trees",
            "model": "hist_gb",
            "columns": "all",
            "params": {"max_depth": 3},
        },
        {
            "change": "boosting that learns more slowly",
            "model": "hist_gb",
            "columns": "all",
            "params": {"max_depth": 3, "learning_rate": 0.03},
        },
    ],
    # How tries are scored: "roc_auc" (how well scores rank "yes" above "no") or
    # "accuracy" (the share of rows labeled right). Higher is better for both.
    "METRIC": "roc_auc",
    # The shares of rows kept for validation and for the final test.
    "VAL_SIZE": 0.2,
    "TEST_SIZE": 0.2,
    # Where to save the log as CSV. None keeps it in the notebook only. Save it under
    # your project folder, never in the repository.
    "SAVE_TO": None,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.experiments import ExperimentLog, best_of_many
from dskit.tabular.model_selection import classifiers
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

pd.set_option("display.precision", 3)
df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
X = df[CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]]
y = (df[CONFIG["TARGET"]] == CONFIG["POSITIVE_LABEL"]).astype(int)

X_rest, X_test, y_rest, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], stratify=y, random_state=settings.SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_rest, y_rest, test_size=CONFIG["VAL_SIZE"] / (1 - CONFIG["TEST_SIZE"]), stratify=y_rest,
    random_state=settings.SEED,
)  # fmt: skip
print(f"train {len(X_train):,}, validation {len(X_val):,}, test {len(X_test):,} rows "
      "(the test rows stay locked until the end)")  # fmt: skip


# %%
def score(model, X_part, y_part):
    """The chosen metric on one part of the data, higher is better."""
    if CONFIG["METRIC"] == "roc_auc":
        return roc_auc_score(y_part, model.predict_proba(X_part)[:, 1])
    return accuracy_score(y_part, model.predict(X_part))


def build(try_settings):
    """The pipeline one try describes: preparation for its columns, then its model."""
    numeric = CONFIG["NUMERIC"]
    categorical = CONFIG["CATEGORICAL"] if try_settings["columns"] == "all" else []
    model = classifiers([try_settings["model"]])[try_settings["model"]]
    model.set_params(**try_settings.get("params", {}))
    return make_pipeline(build_preprocessor(numeric, categorical), model), numeric + categorical


# %% [markdown]
# ## Run the tries
#
# Each try trains on the training rows and is scored on the validation rows. The
# training score is logged too. A training score far above the validation score means
# the model memorizes the training rows
# ([overfitting](../../docs/glossary.md#fitting)).

# %%
log = ExperimentLog(CONFIG["METRIC"])
fitted = {}
for try_number, try_settings in enumerate(CONFIG["TRIES"], start=1):
    with log.timed(str(try_number), try_settings["change"]) as entry:
        pipeline, columns = build(try_settings)
        pipeline.fit(X_train[columns], y_train)
        entry["score"] = score(pipeline, X_val[columns], y_val)
        entry["train score"] = score(pipeline, X_train[columns], y_train)
    fitted[str(try_number)] = (pipeline, columns)
if CONFIG["SAVE_TO"]:
    print("saved to", log.save(CONFIG["SAVE_TO"]))
log.table()

# %%
log_table = log.table()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(log_table.index, log_table["train score"], "o:", label="training rows")
ax.plot(log_table.index, log_table[CONFIG["METRIC"]], "o-", label="validation rows")
ax.set_xlabel("Try")
ax.set_ylabel(CONFIG["METRIC"])
ax.set_title("Every try, in order")
ax.legend()
plt.show()

# %% [markdown]
# ## Choose on validation, then test once
#
# Pick the try with the best validation score. If two are close, prefer the simpler,
# earlier one. Then score it on the test rows, once. Do not go back and try more after
# seeing the test score, or the test set becomes a second validation set. The table
# puts the baseline first: a dummy that always gives the most common answer.

# %%
best_try = log.best()
pipeline, columns = fitted[best_try.name]
test_score = score(pipeline, X_test[columns], y_test)
baseline, baseline_columns = build({"model": "dummy", "columns": "all"})
baseline.fit(X_train[baseline_columns], y_train)
print(f"chosen: try {best_try.name} ({best_try['change']})")
print(f"validation minus test: {best_try[CONFIG['METRIC']] - test_score:+.3f}")
pd.DataFrame(
    {
        f"validation {CONFIG['METRIC']}": [
            score(baseline, X_val[baseline_columns], y_val),
            best_try[CONFIG["METRIC"]],
        ],
        f"test {CONFIG['METRIC']}": [score(baseline, X_test[baseline_columns], y_test), test_score],
    },
    index=["baseline (dummy)", f"try {best_try.name}"],
)

# %% [markdown]
# ## How much can choosing flatter a score?
#
# Suppose every try were equally good, with the chosen try's validation accuracy. Each
# validation score would still wobble by chance, because the validation set is small.
# The table simulates that: the best of n such tries, on this many validation rows,
# beats the true accuracy by the "optimism" column. More tries, or fewer validation
# rows, mean more optimism. So a small gain on validation after many tries may be luck.
#
# The table is always in accuracy, whatever `METRIC` is, because the simulation counts
# right and wrong answers. With `METRIC` set to `roc_auc`, read it as a guide to the
# size of the effect, not as points of ROC AUC.

# %%
val_accuracy = accuracy_score(y_val, pipeline.predict(X_val[columns]))
if 0 < val_accuracy < 1:
    tries = sorted({1, 2, 5, len(CONFIG["TRIES"]), 20, 50})
    display(best_of_many(val_accuracy, len(X_val), tries=tries).round(3))
else:
    print(f"The chosen try's validation accuracy is {val_accuracy:.0f}, so chance cannot "
          "move it in the simulation. The table is skipped.")  # fmt: skip
