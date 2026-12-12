# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Multiclass classification template
#
# Which of several kinds is each case: which species, which product line, which type of
# support ticket? A multiclass model picks one of three or more classes for each row.
# One score cannot tell you which classes it gets right, so this
# [template](../../docs/glossary.md#data-and-set-up) scores each class on its own. It is
# a notebook you copy and point at your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your file, the column to predict, and the input columns. Then run every
# cell from the top. The demo predicts the species of Palmer penguins from their
# measurements.
#
# The steps:
# 1. Set aside a [test set](../../docs/glossary.md#splitting-and-validation), rows kept
#    unseen until the final score. It keeps the same share of each class as the rest.
# 2. Count the rows in each class. A rare class is easy to miss.
# 3. Compare models by macro F1, using
#    [cross-validation](../../docs/glossary.md#splitting-and-validation). F1 balances
#    precision and recall; macro F1 averages it over the classes. The "dummy" model
#    always guesses the most common class. It is the
#    [baseline](../../docs/glossary.md#splitting-and-validation) every real model must
#    beat.
# 4. Score the best model on the test set, class by class, with the
#    [confusion matrix](../../docs/glossary.md#scores-for-predicting-categories) and
#    [per-class recall](../../docs/glossary.md#scores-for-predicting-categories).
# 5. List the mix-ups it makes most often.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/04-classification/multiclass-origin/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "penguins",
    # The column to predict. It holds three or more classes.
    "TARGET": "species",
    # Number columns to use as inputs. The demo leaves out bill length and island: with
    # them every test penguin is right, and there are no mistakes to learn from.
    "NUMERIC": ["bill_depth_mm", "flipper_length_mm", "body_mass_g"],
    # Text columns whose values have no order.
    "CATEGORICAL": ["sex"],
    # The models to compare. Choose any of: dummy, logistic, tree, random_forest,
    # hist_gb, lightgbm. Keep "dummy" as the baseline. (xgboost needs classes coded as
    # numbers 0, 1, 2, and so on.)
    "MODELS": ["dummy", "logistic", "random_forest", "hist_gb"],
    # The share of rows kept aside for the final test (0.2 = 20%). Raise it to 0.3 if
    # your rarest class has under about 50 rows, so its test score is steadier.
    "TEST_SIZE": 0.2,
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row.
    "MAX_ROWS": 20_000,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from IPython.display import display
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.eda.plots import confusion_heatmap
from dskit.tabular.model_selection import classifiers, compare_models
from dskit.tabular.multiclass import confused_pairs, per_class_table
from dskit.tabular.pipelines import build_preprocessor, make_pipeline

pd.set_option("display.precision", 3)
df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)
if "dummy" not in CONFIG["MODELS"]:
    raise ValueError("Include dummy in MODELS to measure the gain over the baseline.")
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

y = df[CONFIG["TARGET"]].astype(str)
X = df[CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], stratify=y, random_state=settings.SEED
)
classes = sorted(y.unique())
print(f"{len(df):,} rows; train {len(X_train):,}, test {len(X_test):,}; {len(classes)} classes")

# %% [markdown]
# ## Count the classes
#
# If one class is much smaller than the others, a model can ignore it and still score
# well overall. The per-class scores below show whether it does.

# %%
y_train.value_counts().to_frame("rows").assign(
    share=lambda table: table["rows"] / table["rows"].sum()
)

# %% [markdown]
# ## Compare models
#
# First place sets which model to try. A small gap compared with the variation
# between folds gives little reason to expect that order on new data.
#
# Macro F1 gives every class the same weight, however many rows it has, so a model
# cannot score well by getting only the big classes right. The `std` column shows how
# much the score moves between slices.

# %%
preprocessor = build_preprocessor(CONFIG["NUMERIC"], CONFIG["CATEGORICAL"])
models = classifiers(CONFIG["MODELS"])
comparison = compare_models(models, X_train, y_train, preprocessor, scoring="f1_macro")
comparison

# %% [markdown]
# ## Score each class on the test set
#
# Read the table one row at a time:
# * **recall:** of the real cases of this class, the share the model labels correctly;
# * **precision:** of the cases the model labels as this class, the share that really are;
# * **F1:** a balance of the two.
#
# The last two rows average the classes in two ways:
# * the **macro average** counts every class the same;
# * the **weighted average** counts each class by its share of the rows.
#
# When the two differ a lot, the model does better on the big classes than on the small
# ones. The weighted average then hides the weak spot, and the macro average shows it.
#
# The short table first puts the model next to the baseline: the dummy, which gives
# every row the most common class.

# %%
real_models = [name for name in comparison.index if name != "dummy"]
if not real_models:
    raise ValueError(
        "MODELS holds only the dummy, so there is no model to choose. "
        "Add a real model to MODELS, such as 'logistic'."
    )
best_name = real_models[0]  # the comparison lists the best model first
pipeline = make_pipeline(preprocessor, models[best_name]).fit(X_train, y_train)
predicted = pipeline.predict(X_test)
dummy = make_pipeline(preprocessor, classifiers(["dummy"])["dummy"]).fit(X_train, y_train)
guesses = {"dummy (most common class)": dummy.predict(X_test), best_name: predicted}
display(
    pd.DataFrame(
        {
            name: {
                "test accuracy": (guess == y_test).mean(),
                "test macro F1": f1_score(y_test, guess, average="macro", zero_division=0),
            }
            for name, guess in guesses.items()
        }
    ).T
)
per_class_table(y_test, predicted, labels=classes)

# %% [markdown]
# ## The confusion matrix
#
# Each row is a real class and each column a predicted one, so the diagonal holds the
# right answers. The left grid shows counts. The right grid divides each row by its
# total, so the diagonal is the recall of each class.

# %%
predicted_series = pd.Series(predicted, index=y_test.index)
counts = pd.crosstab(y_test, predicted_series)
counts = counts.reindex(index=classes, columns=classes, fill_value=0)

fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
confusion_heatmap(counts.to_numpy(), labels=classes, title="Counts (test)", ax=axes[0])
shares = counts.div(counts.sum(axis=1), axis=0)
confusion_heatmap((100 * shares).round().astype(int).to_numpy(), labels=classes,
                  title="% of each real class (test)", ax=axes[1])  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## The most common mix-ups
#
# The real class, what the model said instead, and how often. Mix-ups between two
# classes that look alike in your inputs are hard to fix with a different model. They
# usually need a column that tells the two apart.

# %%
confused_pairs(y_test, predicted, labels=classes)
