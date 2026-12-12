# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # A loop that improves its own settings (experimental)
#
# This notebook runs an automated search over a model's settings; it is not a system that
# makes itself smarter. It is an experiment: an idea to explore, not a recommended
# practice. It builds a loop that tries to improve a model with no person in between:
# 1. A proposer suggests one change to the model's settings.
# 2. The loop trains the model with the new settings, within a fixed budget.
# 3. It keeps the change only if the validation score improves, and otherwise throws it
#    away.
# 4. Repeat.
#
# What this is: an automated search over settings, like tuning, run one small step at a
# time. What it is not: a system that makes itself smarter. It changes values in a
# settings dictionary, never code, and it can only find settings inside the lists you
# give it. Every "improvement" it keeps is judged on the same validation rows, so it
# also learns their quirks. The notebook therefore reports the gain on validation next
# to the gain on test rows the loop never saw.
#
# The pattern is the same as Andrej Karpathy's
# [autoresearch](https://github.com/karpathy/autoresearch) project, where an AI agent
# edits a training script, trains for a fixed five minutes, and keeps the edit if the
# validation score improves. Here the proposer is simpler and the edits are smaller.
#
# **Budget:** each run may do a fixed amount of arithmetic, a stand-in for a fixed time.
# A bigger network costs more per row, so within the budget it sees fewer rows. Counting
# arithmetic instead of seconds makes the run repeat on any computer.
#
# **Data:** UCI Adult (Census Income), via OpenML (CC BY 4.0). The model predicts whether
# a person's income is over $50,000 from census answers. FAST mode uses a small shared
# sample of the same table instead.

# %%
# Set to True to let a language model propose changes too, through the dskit.llm settings
# (an endpoint you set, or a small local model). The committed run uses only the offline
# proposers.
USE_LLM = False

# %%
import itertools
import json
import re
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from dskit import settings
from dskit.data import load_dataset
from dskit.tabular.pipelines import build_preprocessor

pd.set_option("display.float_format", "{:.4f}".format)

# %% [markdown]
# ## The data and the model
#
# The model is a small neural network from scikit-learn. The rows are split into 20,000
# training rows, 2,000 validation rows that judge every change, and 10,000 test rows
# that only the final report uses (FAST mode: fewer).

# %%
people = load_dataset("adult_income")
text_columns = people.select_dtypes("string").columns
people[text_columns] = people[text_columns].astype("str")
numeric = ["age", "education_num", "capital_gain", "capital_loss", "hours_per_week"]
categorical = ["workclass", "marital_status", "occupation", "relationship", "sex"]
y_all = (people["class"] == ">50K").astype(int).to_numpy()

n_test, n_val, n_train = settings.pick((400, 400, 800), (10_000, 2_000, 20_000))
order = np.random.default_rng(settings.SEED).permutation(len(people))
test_rows, val_rows = order[:n_test], order[n_test : n_test + n_val]
train_rows = order[n_test + n_val : n_test + n_val + n_train]
preprocessor = build_preprocessor(numeric, categorical)
preprocessor.fit(people.iloc[train_rows][numeric + categorical])


def matrix(rows):
    """The preprocessed inputs for these rows, as a dense array."""
    transformed = preprocessor.transform(people.iloc[rows][numeric + categorical])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    return np.asarray(transformed, dtype="float64")


X_train, X_val, X_test = matrix(train_rows), matrix(val_rows), matrix(test_rows)
y_train, y_val, y_test = y_all[train_rows], y_all[val_rows], y_all[test_rows]
print(f"train {len(X_train):,}, validation {len(X_val):,}, test {len(X_test):,}; "
      f"{X_train.shape[1]} inputs")  # fmt: skip

# %% [markdown]
# ## The settings the loop may change
#
# `CONFIG` holds the model's settings. `CHOICES` lists the values each may take. The
# loop changes one value at a time and never anything else. The start is deliberately
# plain: a narrow network that learns slowly.

# %%
CONFIG = {"width": 8, "layers": 1, "learning_rate": 0.0001, "batch_size": 16, "alpha": 0.0}
CHOICES = {
    "width": [4, 8, 16, 32, 64, 128],  # units per hidden layer
    "layers": [1, 2, 3],  # hidden layers
    "learning_rate": [0.0001, 0.0003, 0.001, 0.003, 0.01, 0.03],  # step size
    "batch_size": [16, 32, 64, 128, 256, 512],  # rows per update
    "alpha": [0.0, 0.00001, 0.0001, 0.001, 0.01],  # penalty on large weights
}
BUDGET = settings.pick(2e7, 2e8)  # arithmetic per run, a stand-in for a fixed time


def n_weights(config) -> int:
    """How many numbers the network learns, for these settings."""
    sizes = [X_train.shape[1]] + [config["width"]] * config["layers"] + [1]
    # Each layer has a weight per input and output pair, plus a bias per output
    return sum(
        n_inputs * n_outputs + n_outputs for n_inputs, n_outputs in itertools.pairwise(sizes)
    )


def train(config, seed: int = 0):
    """Train within the budget and return the model and how many rows it saw.

    Each row costs about three passes through the weights (one forward, two back), so
    the budget buys ``BUDGET / (3 * weights)`` rows: fewer for a bigger network.
    """
    rows_allowed = int(BUDGET / (3 * n_weights(config)))
    model = MLPClassifier(
        hidden_layer_sizes=(config["width"],) * config["layers"],
        learning_rate_init=config["learning_rate"], batch_size=config["batch_size"],
        alpha=config["alpha"], random_state=seed,
    )  # fmt: skip
    rng = np.random.default_rng(seed)
    rows_seen = 0
    while rows_seen < rows_allowed:
        batch_rows = rng.permutation(len(X_train))[: rows_allowed - rows_seen]
        model.partial_fit(X_train[batch_rows], y_train[batch_rows], classes=[0, 1])
        rows_seen += len(batch_rows)
    return model, rows_seen


def accuracy(model, X, y) -> float:
    return float((model.predict(X) == y).mean())


start_model, start_rows = train(CONFIG)
print(f"start: {n_weights(CONFIG):,} weights, {start_rows:,} rows seen "
      f"({start_rows / len(X_train):.1f} passes over the training rows)")  # fmt: skip
print(f"start validation accuracy: {accuracy(start_model, X_val, y_val):.4f}")

# %% [markdown]
# ## The proposers
#
# A proposer looks at the current settings and suggests one change.
# * **Random:** pick a setting at random and a new value for it at random.
# * **Greedy:** go through the settings in turn and try the next value up, then the
#   next value down.
#
# The optional language-model proposer sends the log so far and the choices, and asks
# for one change as JSON. An answer it cannot read, or a value not in the list, falls
# back to a random change.


# %%
def random_proposer(config, history, rng):
    setting = rng.choice(list(CHOICES))
    value = rng.choice([option for option in CHOICES[setting] if option != config[setting]])
    return str(setting), value.item() if hasattr(value, "item") else value


def greedy_proposer(config, history, rng):
    step = len(history)
    setting = list(CHOICES)[(step // 2) % len(CHOICES)]
    values = CHOICES[setting]
    current = values.index(config[setting])

    # Even steps try the next value up, odd steps the next value down
    new_index = current + (1 if step % 2 == 0 else -1)
    if not 0 <= new_index < len(values):  # at the end of the list: go the other way
        new_index = current + (-1 if step % 2 == 0 else 1)
    return setting, values[new_index]


def llm_proposer(config, history, rng):
    from dskit import llm

    prompt = (
        "You tune a small neural network. Suggest one change to its settings that may "
        "raise validation accuracy. Reply with JSON only, like "
        '{"setting": "width", "value": 32}.\n'
        f"Current settings: {json.dumps(config)}\nAllowed values: {json.dumps(CHOICES)}\n"
        f"Tries so far (setting, value, validation accuracy, kept): {json.dumps(history[-10:])}"
    )
    found = llm.endpoint()  # an endpoint you set, else the small local model
    if found:
        answer = llm.ask_endpoint([prompt], **found, max_tokens=40)[0]
    else:
        answer = llm.ask_local([prompt], max_new_tokens=40, max_length=1024)[0]
    # Read the two fields with patterns, since a small model may not finish the JSON.
    setting_match = re.search(r'"setting"\s*:\s*"(\w+)"', answer)
    value_match = re.search(r'"value"\s*:\s*(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?)', answer)
    if setting_match and value_match and setting_match.group(1) in CHOICES:
        setting, value = setting_match.group(1), float(value_match.group(1))
        allowed = [option for option in CHOICES[setting] if np.isclose(option, value)]
        if allowed and allowed[0] != config[setting]:
            return setting, allowed[0]
    return random_proposer(config, history, rng)


# %% [markdown]
# ## The loop
#
# Each step: propose, train within the budget, score on validation, keep or discard.
# Everything is logged, including the changes that were thrown away.


# %%
def improve(proposer, steps: int, seed: int = 0):
    """Run the loop from CONFIG and return the final settings, their model, and the log."""
    rng = np.random.default_rng(seed)
    config = dict(CONFIG)
    model, _ = train(config)
    best_score = accuracy(model, X_val, y_val)
    history, rows = [], []
    for step in range(1, steps + 1):
        setting, value = proposer(config, history, rng)
        trial = {**config, setting: value}

        start_time = time.perf_counter()
        trial_model, rows_seen = train(trial)
        score = accuracy(trial_model, X_val, y_val)
        kept = score > best_score

        history.append([setting, value, round(score, 4), kept])
        rows.append({"step": step, "change": f"{setting} -> {value}",
                     "validation accuracy": score, "rows seen": rows_seen,
                     "seconds": time.perf_counter() - start_time, "kept": kept})  # fmt: skip
        if kept:
            config, model, best_score = trial, trial_model, score
    return config, model, pd.DataFrame(rows).set_index("step")


STEPS = settings.pick(4, 30)
proposers = {"random": random_proposer, "greedy": greedy_proposer}
if USE_LLM:
    proposers["language model"] = llm_proposer
runs = {name: improve(proposer, STEPS) for name, proposer in proposers.items()}
for name, (config, _, log) in runs.items():
    print(f"{name}: kept {log['kept'].sum()} of {len(log)} changes; final settings {config}")
runs["random"][2]

# %%
fig, ax = plt.subplots(figsize=(9, 4))
start_val = accuracy(start_model, X_val, y_val)
for name, (_, _, log) in runs.items():
    best_so_far = np.maximum.accumulate(np.r_[start_val, log["validation accuracy"]])
    ax.step(np.arange(len(best_so_far)), best_so_far, where="post", label=f"{name}: best so far")
    ax.plot(log.index, log["validation accuracy"], ".", alpha=0.5)
ax.set_xlabel("Step")
ax.set_ylabel("Validation accuracy")
ax.set_title("Each dot is one proposed change; the line is what the loop kept")
ax.legend()
plt.show()

# %% [markdown]
# ## The gain on validation, next to the gain on test
#
# The loop chose every change on the validation rows. The test rows played no part, so
# they give a separate estimate of the gain for these rows.
#
# Two simple baselines are scored the same way. The majority class always predicts the
# most common answer in the training rows. Logistic regression is a plain linear model,
# fit on the same training rows without the budget, so it trains to the end.

# %%
# The start settings first, then each proposer's final settings
candidates = {"start": (CONFIG, start_model, None), **runs}
report = []
for name, (config, model, _) in candidates.items():
    report.append({"settings": name, "validation accuracy": accuracy(model, X_val, y_val),
                   "test accuracy": accuracy(model, X_test, y_test)})  # fmt: skip
baselines = {
    "majority class": DummyClassifier(strategy="most_frequent"),
    "logistic regression": LogisticRegression(max_iter=2_000),
}
for name, model in baselines.items():
    model.fit(X_train, y_train)
    report.append({"settings": name, "validation accuracy": accuracy(model, X_val, y_val),
                   "test accuracy": accuracy(model, X_test, y_test)})  # fmt: skip
report = pd.DataFrame(report).set_index("settings")
gains = report.loc[list(runs)] - report.loc["start"]
gains.columns = ["gain on validation", "gain on test"]
print(report.to_string())
chosen = report.loc[list(runs), "validation accuracy"].idxmax()
lead = report.loc[chosen, "test accuracy"] - report.loc["logistic regression", "test accuracy"]
print(f"best tuned network's lead over logistic regression on test: {lead:.4f}")
gains

# %% [markdown]
# ## Is the gain bigger than the luck of one training run?
#
# A network's score also depends on its random start. So retrain the start settings and
# each final setting with three new seeds, and score them on the test rows.

# %%
seed_rows = []
for name, (config, _, _) in candidates.items():
    for seed in settings.pick([1], [1, 2, 3]):
        model, _ = train(config, seed=seed)
        seed_rows.append(
            {"settings": name, "seed": seed, "test accuracy": accuracy(model, X_test, y_test)}
        )
seeds = pd.DataFrame(seed_rows)
seeds.groupby("settings")["test accuracy"].agg(["mean", "min", "max"])

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **The observed gain is smaller on the test set.** Starting at 0.8490 validation
#   accuracy, the random proposer kept 4 of 30 changes and reached 0.8610.
#   Accuracy on the test rows went from 0.8460 to 0.8539.
#   The gain was 0.0120 on validation and 0.0079 on test.
#   One split cannot tell how much of that gap comes from selection or sampling.
# * **The greedy proposer gained less.** It kept 3 of 30 changes, for 0.0080 on
#   validation and 0.0058 on test. One run of each is one sample, so do not read the
#   order of the two proposers as general.
# * **The gain survives new seeds.** Retrained with three new seeds, the start settings
#   average 0.8488 on test (0.8479 to 0.8494) and the random proposer's settings 0.8538
#   (0.8515 to 0.8555). These runs reuse the same test rows and cannot tell whether
#   the gain would hold for new people.
# * **The tuned network beats both baselines, but only just beats the plain one.** On
#   test, always predicting the majority class scores 0.7617 and logistic regression
#   0.8488, against 0.8539 for the random proposer's settings. In this run the start
#   network (0.8460) scores below logistic regression, and across three new seeds the
#   start settings average 0.8488, the same. So the first part of the loop's gain only
#   reaches a plain linear model. The lead that remains is 0.0051, and all three new
#   seeds of the tuned settings (0.8515 to 0.8555) stay above 0.8488.
# * **Small changes could reflect noise.** Step 28 was kept for a validation score of 0.8610
#   against 0.8605, a difference of one row in 2,000. The loop keeps any rise, however
#   small, so its log needs a person's reading.
# * **The budget shapes what wins.** A network 128 wide sees only 3,010 rows within the
#   budget, against 188,857 for the start, and scores lower. A loop with a fixed budget
#   favors settings that learn fast, not settings that would be best with unlimited time.
# * **What it is not.** The loop changed five numbers in a dictionary, within lists a
#   person wrote. It did not write code, invent a setting, or judge whether a gain was
#   worth having. It is an automated search with a log.
#
# ## What to take from this
#
# * An automated loop is a search, and it needs the same guard as any search: a test set
#   it never sees, and a report of the gain there, not on validation.
# * Keep a log of every step, including the changes it threw away. The log is how you
#   check what the loop really did.
# * The loop can only find what the choices allow. Choosing the choices is still your
#   job.
