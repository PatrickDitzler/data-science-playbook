# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Tune a model template
#
# Does a model get better if you change its settings? The settings you choose before
# training, such as how deep each tree may grow, are
# [hyperparameters](../../docs/glossary.md#fitting). Trying values and keeping the best is
# tuning. This [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy
# and point at your own data. It tunes one model with a fixed budget of tries and checks
# whether tuning beat the default settings.
#
# Each try is scored with [cross-validation](../../docs/glossary.md#splitting-and-validation):
# the training rows are split into parts (folds), the model trains on all but one, is
# scored on that one, and the parts take turns. That gives a steadier score than one
# split. The tries are a [random search](../../docs/glossary.md#fitting): each draws one
# value per setting at random from your lists. With a fixed budget, a random search often
# finds good settings faster than trying every combination.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. The demo predicts whether a person's income
# is over $50,000 from census answers, with gradient boosting.
#
# The steps:
# 1. Keep a [test set](../../docs/glossary.md#splitting-and-validation) aside.
# 2. Score the model with its default settings, by cross-validation.
# 3. Run the random search with your budget of tries.
# 4. Compare the gain with the spread between folds. A gain smaller than that spread may
#    be luck.
# 5. Score the default and the tuned model on the test set, once each.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/11-experiments/experiment-log/`, whose last tries tune a model the
# same way.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "adult_income",
    # The yes/no column to predict, and the value in it that means "yes".
    "TARGET": "class",
    "POSITIVE_LABEL": ">50K",
    # Number columns and text columns to use as inputs.
    "NUMERIC": ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"],
    "CATEGORICAL": ["workclass", "marital_status", "occupation", "relationship", "sex"],
    # The model to tune: logistic, tree, random_forest, or hist_gb.
    "MODEL": "hist_gb",
    # The values each setting may take. Use the model's own setting names. A list gives
    # the choices. The demo's settings are for hist_gb (gradient boosting).
    "SEARCH": {
        "learning_rate": [0.01, 0.03, 0.1, 0.3],
        "max_depth": [None, 3, 5, 8],
        "max_leaf_nodes": [7, 15, 31, 63],
        "min_samples_leaf": [10, 20, 50, 100],
        "l2_regularization": [0.0, 0.1, 1.0, 10.0],
    },
    # How many tries the search gets. Each try costs CV_FOLDS fits.
    "N_TRIES": 20,
    # How many parts (folds) cross-validation splits the training rows into.
    "CV_FOLDS": 5,
    # How tries are scored: "roc_auc" or "accuracy". Higher is better for both.
    "METRIC": "roc_auc",
    # The share of rows kept aside for the final test (0.2 = 20%).
    "TEST_SIZE": 0.2,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 10_000,
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, cross_val_score, train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.tabular.model_selection import classifiers
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

pd.set_option("display.precision", 4)
df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

X = df[CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]]
y = (df[CONFIG["TARGET"]] == CONFIG["POSITIVE_LABEL"]).astype(int)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], stratify=y, random_state=settings.SEED
)
n_folds = settings.pick(2, CONFIG["CV_FOLDS"])
print(f"train {len(X_train):,} rows, test {len(X_test):,} rows; {n_folds}-fold cross-validation")


# %%
def new_pipeline():
    """A fresh pipeline: column preparation, then the model with its default settings."""
    model = classifiers([CONFIG["MODEL"]])[CONFIG["MODEL"]]
    return make_pipeline(build_preprocessor(CONFIG["NUMERIC"], CONFIG["CATEGORICAL"]), model)


def test_score(model):
    """The chosen metric on the test rows. Call it once per model, at the end."""
    if CONFIG["METRIC"] == "roc_auc":
        return roc_auc_score(y_test, model.predict_proba(X_test)[:, 1])
    return accuracy_score(y_test, model.predict(X_test))


# %% [markdown]
# ## Default settings first
#
# Start with a dummy model that gives every row the training class shares.
# Then compare the default settings with the search. The spread shows how
# much the score varies across folds. It is not a test of the gain.

# %%
dummy = DummyClassifier(strategy="prior").fit(X_train, y_train)
dummy_scores = cross_val_score(
    dummy, X_train, y_train, scoring=CONFIG["METRIC"], cv=n_folds, error_score="raise"
)
default_scores = cross_val_score(
    new_pipeline(), X_train, y_train, scoring=CONFIG["METRIC"], cv=n_folds, error_score="raise"
)
if not np.isfinite([dummy_scores, default_scores]).all():
    raise ValueError("Undefined score. Check that every fold has both classes.")
print(f"default settings: {CONFIG['METRIC']} {default_scores.mean():.4f} "
      f"(fold spread, standard deviation {default_scores.std():.4f})")  # fmt: skip

# %% [markdown]
# ## Random search with a fixed budget
#
# Every try draws one value for each setting. The search keeps the try with the best
# average score across folds.

# %%
# The pipeline names its model step "model", so each setting gets that prefix.
search_space = {f"model__{setting}": values for setting, values in CONFIG["SEARCH"].items()}
search = RandomizedSearchCV(
    new_pipeline(),
    search_space,
    n_iter=settings.pick(3, CONFIG["N_TRIES"]),
    scoring=CONFIG["METRIC"],
    cv=n_folds,
    error_score="raise",
    random_state=settings.SEED,
)
search.fit(X_train, y_train)
if not np.isfinite(search.cv_results_["mean_test_score"]).all():
    raise ValueError("A search score is undefined. Check the metric and folds.")


def short_name(column):
    """'param_model__max_depth' becomes 'max_depth', 'mean_test_score' becomes 'mean score'."""
    return column.replace("param_model__", "").replace("_test_score", " score")


tries = pd.DataFrame(search.cv_results_)
setting_columns = [column for column in tries.columns if column.startswith("param_model__")]
tries = tries[setting_columns + ["mean_test_score", "std_test_score"]].rename(columns=short_name)
tries.index = pd.RangeIndex(1, len(tries) + 1, name="try")
tries.sort_values("mean score", ascending=False).head(10)

# %%
best_so_far = tries["mean score"].cummax()
fig, ax = plt.subplots(figsize=(8, 4))
ax.plot(tries.index, tries["mean score"], "o", color="tab:gray", label="each try")
ax.step(tries.index, best_so_far, where="post", label="best so far")
ax.axhline(default_scores.mean(), color="tab:red", linestyle="--", label="default settings")
ax.set_xlabel("Try")
ax.set_ylabel(f"{CONFIG['METRIC']} (cross-validated)")
ax.set_title("Most of the gain often comes in the first few tries")
ax.legend()
plt.show()

# %% [markdown]
# ## Is the gain bigger than the noise?
#
# The tuned score is the best of many tries, so it is a little flattered (the
# `11-experiments/experiment_log` template shows why). Compare the gain with the fold
# spread of the default settings as a rough check. The folds share training rows,
# so the spread cannot establish whether the gain will hold on new data.

# %%
gain = search.best_score_ - default_scores.mean()
best_settings = {
    setting.replace("model__", ""): value for setting, value in search.best_params_.items()
}
print(f"best settings: {best_settings}")
print(f"cross-validated gain over the defaults: {gain:+.4f}")
print(f"fold spread of the defaults: {default_scores.std():.4f}")
if gain > default_scores.std():
    print("gain is larger than the fold spread")
else:
    print("gain is within the fold spread: tuning may not help, so prefer the defaults")

# %% [markdown]
# ## Test once
#
# Fit the default model on all the training rows, and score both models on the test
# rows. `search.best_estimator_` is already refit on all the training rows.
# The saved demo retains the original default and tuned scores alongside
# the dummy comparison added later on the same split.

# %%
default_model = new_pipeline().fit(X_train, y_train)
scores = pd.DataFrame(
    {
        "cross-validated": [dummy_scores.mean(), default_scores.mean(), search.best_score_],
        "test": [test_score(dummy), test_score(default_model), test_score(search.best_estimator_)],
    },
    index=pd.Index(["dummy", "default settings", "tuned settings"], name=CONFIG["METRIC"]),
)
scores.loc["tuned minus default"] = scores.loc["tuned settings"] - scores.loc["default settings"]
scores
