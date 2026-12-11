# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Many tries on one problem, and what the best score hides
#
# This notebook makes 37 tries at one prediction problem and keeps a log of every one.
# It then asks a question most projects skip: when you pick the try with the best
# validation score, how much does that score flatter it?
#
# The tries follow the order in Andrej Karpathy's
# [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/)
# (2019), which works for any model: look at the data, get simple baselines, make a model
# that can fit the training rows well, rein it in, and only then tune. Each try changes
# one thing, so you know what helped.
#
# The rows are split three ways. The model learns from the training rows. The
# validation rows score each try and choose between them. The test rows stay locked
# until the end and score the chosen try once.
#
# **Data:** UCI Adult (Census Income), via OpenML (CC BY 4.0). Each row is one adult
# from the 1994 US census: age, education, job, hours worked, and whether their income
# was over $50,000. FAST mode uses a small shared sample of the same table instead.

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.model_selection import ParameterSampler

from dskit import settings
from dskit.data import load_dataset
from dskit.experiments import ExperimentLog, best_of_many
from dskit.tabular.model_selection import classifiers
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

pd.set_option("display.float_format", "{:.4f}".format)
rng = np.random.default_rng(settings.SEED)

# %% [markdown]
# ## 1. Look at the data

# %%
people = load_dataset("adult_income")
text_columns = people.select_dtypes("string").columns
people[text_columns] = people[text_columns].astype("str")
numeric = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
categorical = ["workclass", "marital_status", "occupation", "relationship", "sex"]
y_all = (people["class"] == ">50K").astype(int)
print(f"{len(people):,} people; share over $50,000: {y_all.mean():.3f}")
people[numeric + categorical].head()

# %% [markdown]
# The rows are split into 10,000 test rows, a pool of 10,000 rows to draw validation sets
# from, and 20,000 training rows (FAST mode: fewer). The first try's validation set is
# 1,000 rows from the pool, a common size for a quick check. Later the notebook draws
# many more validation sets from the pool, to see how much the choice depends on luck.

# %%
n_test, n_pool, n_train = settings.pick((400, 400, 800), (10_000, 10_000, 20_000))
n_val = settings.pick(200, 1_000)
order = rng.permutation(len(people))
test_rows = order[:n_test]
pool_rows = order[n_test : n_test + n_pool]
train_rows = order[n_test + n_pool : n_test + n_pool + n_train]
X = people[numeric + categorical]
X_train, y_train = X.iloc[train_rows], y_all.iloc[train_rows]
X_pool, y_pool = X.iloc[pool_rows], y_all.iloc[pool_rows]
X_test, y_test = X.iloc[test_rows], y_all.iloc[test_rows]
first_val_rows = np.arange(n_val)  # the first validation set: the first rows of the pool
print(f"train {len(X_train):,}, validation {n_val:,} (from a pool of {len(X_pool):,}), "
      f"test {len(X_test):,}")  # fmt: skip

# %% [markdown]
# ## 2. Baselines, 3. a model that fits, 4. rein it in
#
# Every try is scored by accuracy, the share of people labeled right. Each one also
# stores its predictions for the whole pool and the test rows. The log uses only the
# first 1,000 pool rows. The rest are for the later check.

# %%
log = ExperimentLog("validation accuracy")
pool_preds, test_preds = {}, {}


def run_try(name, change, predict_fn):
    """Score one try on the validation rows and the training rows, and log it."""
    start = time.perf_counter()
    train_pred, pool_pred, test_pred = predict_fn()
    pool_preds[name], test_preds[name] = pool_pred, test_pred

    val_accuracy = (pool_pred[first_val_rows] == y_pool.to_numpy()[first_val_rows]).mean()
    train_accuracy = (train_pred == y_train).mean()
    log.add(name, change, val_accuracy, time.perf_counter() - start,
            **{"train accuracy": train_accuracy})  # fmt: skip


def fit_model(model_name, columns, **params):
    """A function that fits one pipeline and predicts every part, for run_try."""

    def predict():
        model = classifiers([model_name])[model_name].set_params(**params)
        numeric_used = [column for column in numeric if column in columns]
        categorical_used = [column for column in categorical if column in columns]
        pipeline = make_pipeline(build_preprocessor(numeric_used, categorical_used), model)
        pipeline.fit(X_train[columns], y_train)
        return [pipeline.predict(features[columns]) for features in (X_train, X_pool, X_test)]

    return predict


def married_rule():
    """A one-line rule a person might write: married people earn over $50,000."""
    return [features["marital_status"].str.startswith("Married-civ").astype(int).to_numpy()
            for features in (X_train, X_pool, X_test)]  # fmt: skip


run_try("1", "baseline: always the most common answer", fit_model("dummy", numeric))
run_try("2", "baseline: a rule, married means over $50,000", married_rule)
run_try("3", "logistic regression, number columns", fit_model("logistic", numeric))
run_try("4", "add the text columns", fit_model("logistic", numeric + categorical))
run_try("5", "switch to gradient boosting", fit_model("hist_gb", numeric + categorical))
run_try("6", "bigger trees, to fit the training rows closely",
        fit_model("hist_gb", numeric + categorical, max_leaf_nodes=255, min_samples_leaf=1,
                  max_iter=300))  # fmt: skip
run_try("7", "rein in: bigger leaves and a penalty",
        fit_model("hist_gb", numeric + categorical, min_samples_leaf=100,
                  l2_regularization=1.0))  # fmt: skip
log.table()

# %% [markdown]
# ## 5. Tune: 30 random settings
#
# Each search try draws one value per setting at random and is logged like the others.

# %%
space = {
    "learning_rate": [0.01, 0.03, 0.1, 0.3],
    "max_depth": [None, 3, 5, 8],
    "max_leaf_nodes": [7, 15, 31, 63],
    "min_samples_leaf": [10, 20, 50, 100],
    "l2_regularization": [0.0, 0.1, 1.0, 10.0],
}
sampler = ParameterSampler(space, settings.pick(3, 30), random_state=settings.SEED)
for i, params in enumerate(sampler):
    described = ", ".join(f"{setting}={value}" for setting, value in params.items())
    run_try(f"8.{i + 1}", "random settings: " + described,
            fit_model("hist_gb", numeric + categorical, **params))  # fmt: skip

table = log.table()
log.save(settings.OUTPUT_DIR / "experiment_log.csv")
print(f"{len(table)} tries logged")
table.sort_values("validation accuracy", ascending=False).head(8)

# %% [markdown]
# ## Choose on validation, then test once

# %%
best = log.best()
chosen_test = (test_preds[best.name] == y_test.to_numpy()).mean()
print(f"chosen: try {best.name} ({best['change']})")
print(f"validation accuracy {best['validation accuracy']:.4f}, test accuracy {chosen_test:.4f}")
print(f"validation minus test: {best['validation accuracy'] - chosen_test:+.4f}")

# %% [markdown]
# ## For this lesson only: every try on the test rows
#
# In real work you never score every try on the test rows, because then you would choose
# on them too. Here it shows how validation and test scores line up. Each dot is a try.

# %%
test_truth = y_test.to_numpy()
table["test accuracy"] = [(test_preds[name] == test_truth).mean() for name in table.index]
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(table["validation accuracy"], table["test accuracy"], color="tab:blue")
ax.scatter(best["validation accuracy"], chosen_test, color="tab:red", s=80, label="chosen try")
axis_range = [table[["validation accuracy", "test accuracy"]].min().min() - 0.01, 0.9]
ax.plot(axis_range, axis_range, ":", color="gray", label="validation = test")
ax.set_xlabel("Validation accuracy (1,000 rows)")
ax.set_ylabel("Test accuracy (10,000 rows)")
ax.legend()
plt.show()
strong = table["validation accuracy"] > 0.8
print(f"tries above 0.8 on validation: {strong.sum()}")
print(
    f"their validation accuracy: {table.loc[strong, 'validation accuracy'].min():.4f} "
    f"to {table.loc[strong, 'validation accuracy'].max():.4f}"
)
print(
    f"their test accuracy: {table.loc[strong, 'test accuracy'].min():.4f} "
    f"to {table.loc[strong, 'test accuracy'].max():.4f}"
)
print(f"best test accuracy of any try: {table['test accuracy'].max():.4f} "
      f"(try {table['test accuracy'].idxmax()})")  # fmt: skip

# %% [markdown]
# ## How much does choosing flatter the score?
#
# One validation set is one draw of luck. So draw 500 validation sets of 1,000 rows from
# the pool, and for each one choose the best of n tries, picked at random from the log.
# Then compare the chosen try's score on its 1,000 rows with its score on the other
# 9,000 pool rows, a far steadier yardstick that shares no row with the draw. The
# average gap is the optimism that choosing adds. With 1 try there is no choice, so the
# gap should be about 0.

# %%
names = list(table.index)
pool_correct = {name: pool_preds[name] == y_pool.to_numpy() for name in names}
test_accuracy = table["test accuracy"]
rows = []
for n_tries in [1, 2, 5, 10, len(names)]:
    gaps, picked_test = [], []
    for _ in range(settings.pick(50, 500)):
        draw_rows = rng.choice(len(X_pool), size=n_val, replace=False)
        candidates = rng.choice(names, size=n_tries, replace=False)
        scores = {name: pool_correct[name][draw_rows].mean() for name in candidates}
        pick = max(scores, key=scores.get)
        # Score the pick on the pool rows outside the draw, so the yardstick is independent.
        outside = np.ones(len(X_pool), dtype=bool)
        outside[draw_rows] = False
        gaps.append(scores[pick] - pool_correct[pick][outside].mean())
        picked_test.append(test_accuracy[pick])
    rows.append({"tries to choose from": n_tries, "optimism (average)": np.mean(gaps),
                 "test accuracy of the pick (average)": np.mean(picked_test)})  # fmt: skip
pd.DataFrame(rows).set_index("tries to choose from")

# %% [markdown]
# The real tries differ in skill, so part of choosing is finding a better model, not only
# a luckier draw. For comparison, the simulation below has no real differences at all:
# every try has the same true accuracy as the chosen one, and only luck moves the
# validation score.

# %%
best_of_many(chosen_test, n_val, tries=(1, 2, 5, 10, len(names))).round(4)

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **Each early step paid off, and tuning added almost nothing.** Always answering "not
#   over $50,000" gets 0.7750 of the 1,000 validation people right. Logistic regression on
#   the number columns gets 0.8250, adding the text columns 0.8670, and gradient boosting
#   0.8730. The best of 30 random settings gets 0.8750, within a few people of the
#   default boosting model.
# * **A simple rule can lose to the dumbest baseline.** "Married means over $50,000" gets
#   only 0.7050 right, below always answering no. A baseline you think is sensible still
#   has to be scored.
# * **Bigger trees memorized the training rows.** Try 6 gets 0.9339 of the training rows
#   right but 0.8690 of the validation rows, below the smaller default model. Reining it
#   in (try 7) brings training and validation back close: 0.8788 and 0.8720.
# * **The chosen try scores lower on the test rows.** Try 8.22 has the best validation
#   accuracy, 0.8750, and gets 0.8708 on the 10,000 test rows. The gap, +0.0042, is small
#   here because the validation scores of the strong tries sit close together.
# * **Validation did not find the best try.** Of the 35 tries above 0.8 on validation,
#   the best on the test rows is try 8.8, at 0.8720, not the chosen one. Among strong tries
#   whose scores differ by a few rows in 1,000, the order is mostly luck.
# * **Choosing flatters the score, and the flattery grows with the number of tries.** Over
#   500 fresh validation sets, choosing from 1 try flatters it by 0.0001 on average, and
#   choosing from all 37 by 0.0068. Choosing still helps: the pick's test accuracy rises
#   from 0.8525 with no choice to 0.8695.
# * **Near-copies share their luck.** If 37 equally good tries had independent luck, the
#   best would be flattered by 0.0221. The real tries flatter less, because many are
#   similar models that get the same rows right and wrong. Many tries of different kinds
#   flatter more.
#
# ## Reuse
#
# * Pattern: log every try with what changed and its validation score, choose on
#   validation, and score the chosen try on the test rows once. Report the validation
#   score as flattered. The template `11-experiments/experiment_log` follows it, and
#   `11-experiments/tune_a_model` tunes one model with a fixed budget.
# * Functions: `dskit.experiments.ExperimentLog`, `dskit.experiments.best_of_many`;
#   `dskit.tabular.model_selection.classifiers`; `dskit.tabular.pipelines.build_preprocessor`.
