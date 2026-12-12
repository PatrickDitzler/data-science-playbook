# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Explain a model template
#
# Why did the model say that? When a model turns down a loan or flags a patient, people
# want to know which inputs pushed the answer. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. It trains a yes/no model on a table, then explains it overall and one
# row at a time.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your file, the column to predict, its "yes" value, the input columns,
# and the model. Then run every cell from the top. The demo explains which Titanic
# passengers a model expects to survive.
#
# Two tools answer the question:
# * **[SHAP](../../docs/glossary.md#fitting)** splits one prediction into a
#   [contribution](../../docs/glossary.md#fitting) from each input. The contributions
#   plus the average prediction add up to the prediction. Averaged over many rows, they
#   rank the inputs.
# * **[LIME](../../docs/glossary.md#fitting)** fits a small straight-line model on
#   made-up rows drawn from the training data, weighted toward rows like this one. It
#   reports that model's weights. On tables its weights change little from row to row.
#   It is random, so you run it several times and check that it agrees with itself.
#
# The steps:
# 1. Set aside a [test set](../../docs/glossary.md#splitting-and-validation). Every
#    explanation uses test rows the model never trained on.
# 2. Train the model and check that it beats a
#    [baseline](../../docs/glossary.md#splitting-and-validation). A model no better than
#    guessing is not worth explaining.
# 3. Rank the inputs with SHAP. Check the ranking against permutation importance: how
#    much worse the model does when one input is shuffled.
# 4. Explain a few single rows with SHAP and with LIME, and compare the two.
# 5. Check that LIME gives the same answer with different random
#    [seeds](../../docs/glossary.md#data-and-set-up), the numbers that fix each random
#    draw.
#
# `docs/explaining-models.md` shows how to read each chart.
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
    # The value in TARGET that means "yes". Explanations say what pushes toward it.
    "POSITIVE_LABEL": 1,
    # Number columns to use as inputs.
    "NUMERIC": ["age", "sibsp", "parch", "fare"],
    # Text columns to use as inputs, such as sex or port.
    "CATEGORICAL": ["sex", "embarked", "class"],
    # The model to explain. Choose one of: logistic, tree, random_forest, hist_gb,
    # xgboost, lightgbm. Use the model you plan to rely on. A slow model
    # (random_forest) makes SHAP slow too.
    "MODEL": "hist_gb",
    # Positions of the test rows to explain one by one (0 is the first test row).
    # Each must be below SHAP_ROWS, and below 40 in FAST mode.
    "ROWS_TO_EXPLAIN": [0, 1, 2],
    # How many test rows SHAP explains for the overall ranking. More is steadier but
    # slower.
    "SHAP_ROWS": 200,
    # How many random seeds to run LIME with, to check that it is stable. Raise it if
    # the stability verdicts are borderline.
    "LIME_SEEDS": 5,
    # The share of rows kept aside for the test set (0.2 = 20%).
    "TEST_SIZE": 0.2,
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from IPython.display import display
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

from dskit import explain, settings
from dskit._progress import plain_progress_bars
from dskit.data import load_table
from dskit.data.validation import check_model_table
from dskit.stats.tests import cramers_v
from dskit.tabular.metrics import to_binary
from dskit.tabular.model_selection import classifiers, compare_models
from dskit.tabular.pipelines import build_preprocessor, make_pipeline
from dskit.tabular.thresholds import ranking_scores

# SHAP imports tqdm's notebook progress bars, which warn when ipywidgets is missing.
plain_progress_bars()

df = load_table(CONFIG["DATA"])
check_model_table(df, CONFIG)

features = CONFIG["NUMERIC"] + CONFIG["CATEGORICAL"]
X = df[features]
y = to_binary(df[CONFIG["TARGET"]], CONFIG["POSITIVE_LABEL"])
if y.min() == y.max():  # a wrong POSITIVE_LABEL makes every row "no"
    answers = df[CONFIG["TARGET"]].unique()[:10].tolist()
    raise ValueError(f"Every row has the same answer. Set POSITIVE_LABEL to one of {answers}.")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=CONFIG["TEST_SIZE"], stratify=y, random_state=settings.SEED
)
X_train, X_test = X_train.reset_index(drop=True), X_test.reset_index(drop=True)
print(f"{len(df):,} rows; train {len(X_train):,}, test {len(X_test):,}; "
      f"positive rate {y.mean():.3f}")  # fmt: skip

# %% [markdown]
# ## Train the model and check it beats the baseline
#
# The "dummy" model always guesses the share of "yes" cases.
# [ROC AUC](../../docs/glossary.md#scores-for-predicting-categories) measures how well a
# model ranks "yes" cases above "no" cases: 0.5 is guessing, 1 is perfect.

# %%
preprocessor = build_preprocessor(CONFIG["NUMERIC"], CONFIG["CATEGORICAL"])
models = classifiers(["dummy", CONFIG["MODEL"]])
display(compare_models(models, X_train, y_train, preprocessor, scoring="roc_auc"))

pipeline = make_pipeline(preprocessor, models[CONFIG["MODEL"]]).fit(X_train, y_train)
test_scores = ranking_scores(y_test, pipeline.predict_proba(X_test)[:, 1])
dummy = make_pipeline(preprocessor, models["dummy"]).fit(X_train, y_train)
dummy_scores = ranking_scores(y_test, dummy.predict_proba(X_test)[:, 1])
print("test set, with the baseline first:")
display(
    pd.DataFrame({"dummy": dummy_scores, CONFIG["MODEL"]: test_scores})
    .T[["roc_auc", "average_precision"]]
    .round(3)
)

# %% [markdown]
# ## Which inputs matter most overall (SHAP)
#
# SHAP explains the whole pipeline on the raw inputs. So a text column such as `sex`
# gets one contribution, not one per category. Contributions are in probability points:
# +0.10 means the input raised this row's predicted chance of "yes" by 10 points.
#
# First, a check that SHAP's numbers add up. For every row, the average prediction plus
# the contributions should equal the model's own prediction.

# %%
n_shap = min(settings.pick(40, CONFIG["SHAP_ROWS"]), len(X_test))
shap_result = explain.shap_values_for(pipeline, X_test.head(n_shap), background=X_train,
                                      seed=settings.SEED)  # fmt: skip
largest_gap = explain.additivity_gap(shap_result)
# The average prediction is taken over a sample of training rows (the background).
n_background = min(len(X_train), explain.BACKGROUND_ROWS)
print(f"explained {n_shap} test rows; average prediction over {n_background} sampled "
      f"training rows {shap_result.base_value:.3f} ({shap_result.output}); "
      f"largest additivity gap {largest_gap:.2g}")  # fmt: skip

importance = explain.shap_importance(shap_result)
fig, ax = plt.subplots(figsize=(7, 0.4 * len(importance) + 1))
importance.iloc[::-1].plot.barh(x="feature", y="mean_abs_shap", ax=ax, legend=False,
                                color="tab:blue")  # fmt: skip
ax.set(xlabel="average size of contribution (probability points)", ylabel="",
       title="SHAP: how much each input moves the prediction, on average")  # fmt: skip
plt.tight_layout()
plt.show()
importance.round(3)

# %% [markdown]
# ## Check the ranking with permutation importance
#
# Permutation importance shuffles one input at a time on the test rows and measures how
# much ROC AUC drops. It asks "how much does the model need this input?". SHAP asks "how
# much does this input move the prediction?". They usually agree on the top inputs.
# Where they differ, inputs that carry the same information are the usual reason.
#
# Each shuffle is random, so each drop has a spread across repeats. Do not rank inputs
# whose drop is within its spread: a drop under twice the spread is noise.
#
# The last check finds pairs of inputs that move together. Number pairs use Spearman
# correlation: how well the two rise and fall together, by rank. Pairs with a text
# column use Cramer's V, with numbers cut into five bins. Both run from 0 (no link) to 1
# (perfect link).

# %%
shuffled = permutation_importance(
    pipeline, X_test, y_test, scoring="roc_auc", n_repeats=settings.pick(3, 10),
    random_state=settings.SEED,
)  # fmt: skip
permutation_table = pd.DataFrame(
    {
        "feature": features,
        "auc_drop": shuffled.importances_mean,
        "auc_drop_spread": shuffled.importances_std,
    }
).sort_values("auc_drop", ascending=False, ignore_index=True)
ranks = pd.DataFrame(
    {
        "shap_rank": pd.Series(importance.index + 1, index=importance["feature"]),
        "permutation_rank": pd.Series(
            permutation_table.index + 1, index=permutation_table["feature"]
        ),
        "auc_drop": permutation_table.set_index("feature")["auc_drop"],
        "auc_drop_spread": permutation_table.set_index("feature")["auc_drop_spread"],
    }
)
ranks["moved"] = (ranks["shap_rank"] - ranks["permutation_rank"]).abs()
ranks["within_noise"] = ranks["auc_drop"] < 2 * ranks["auc_drop_spread"]
top_agreement = explain.top_inputs_agree(importance, permutation_table, top=3)
print(f"top 3 inputs shared by SHAP and permutation importance: {top_agreement:.0%}")
moved = ranks[ranks["moved"] >= 2].index.tolist()
print("inputs ranked 2 or more places apart:", ", ".join(moved) if moved else "none")
noisy = ranks[ranks["within_noise"]].index.tolist()
print("drop under twice its spread (do not rank these):", ", ".join(noisy) or "none")
display(ranks.sort_values("shap_rank").round(3))

# Inputs that move together share credit, so neither ranking is the full story.
binned = X_train.copy()
for column in CONFIG["NUMERIC"]:
    binned[column] = pd.qcut(X_train[column], 5, labels=False, duplicates="drop")

pair_links = []
for i, first in enumerate(features):
    for second in features[i + 1 :]:
        if first in CONFIG["NUMERIC"] and second in CONFIG["NUMERIC"]:
            method = "Spearman"
            link = abs(X_train[first].corr(X_train[second], method="spearman"))
        else:
            method = "Cramer's V"
            counts = pd.crosstab(binned[first], binned[second])
            # A column left with one value cannot move with another, so its link is 0.
            link = cramers_v(counts) if min(counts.shape) > 1 else 0.0
        pair_links.append({"pair": f"{first} and {second}", "method": method, "link": link})

links = pd.DataFrame(pair_links, columns=["pair", "method", "link"])  # empty with one input
links = links.sort_values("link", ascending=False, ignore_index=True)
strong = links[links["link"] >= 0.5]
print("inputs that move together (link >= 0.5):", "; ".join(strong["pair"]) or "none")
links.head(5).round(2)

# %% [markdown]
# ## How the top input moves the prediction (dependence plot)
#
# Each dot is one test row: the input's value across, its SHAP contribution up. A rising
# cloud means higher values push toward "yes". A wide vertical spread at one value means
# other inputs change how hard this one pushes.

# %%
top_feature = importance["feature"].iloc[0]
dependence = explain.dependence_table(shap_result, top_feature)
input_values = dependence[top_feature]
if top_feature in CONFIG["CATEGORICAL"]:
    input_values = input_values.fillna("(missing)").astype(str)

fig, ax = plt.subplots(figsize=(7, 4))
ax.scatter(input_values, dependence["contribution"], alpha=0.6)
ax.axhline(0, color="gray", linewidth=0.8)
ax.set(xlabel=top_feature, ylabel="SHAP contribution (probability points)",
       title=f"SHAP dependence: {top_feature}")  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Explain single rows: SHAP and LIME side by side
#
# Bars to the right push toward "yes", bars to the left push toward "no". SHAP bars
# start from the average prediction. LIME bars are the weights of a small straight-line
# model fitted on made-up rows weighted toward this one. Its labels show the value range
# LIME compared.

# %%
lime_samples = settings.pick(500, 2000)
row_agreement = {}
for position in CONFIG["ROWS_TO_EXPLAIN"]:
    shap_table = explain.shap_row(shap_result, position)
    lime_table = explain.lime_tabular_row(pipeline, X_train, X_test.iloc[position],
                                          num_samples=lime_samples, seed=settings.SEED)  # fmt: skip
    row_agreement[position] = explain.top_inputs_agree(shap_table, lime_table, top=3)
    fig, axes = plt.subplots(1, 2, figsize=(13, 0.4 * len(features) + 1.5))
    for ax, table, label_column, value_column in [
        (axes[0], shap_table, "feature", "contribution"),
        (axes[1], lime_table, "rule", "weight"),
    ]:
        shown = table.iloc[::-1]
        colors = np.where(shown[value_column] > 0, "tab:red", "tab:blue")
        ax.barh(shown[label_column].astype(str), shown[value_column], color=colors)
        ax.axvline(0, color="gray", linewidth=0.8)

    prediction = shap_result.model_output[position]
    axes[0].set(title=f"SHAP, test row {position}: {shap_result.base_value:.2f} average "
                      f"-> {prediction:.2f} predicted", xlabel="contribution")  # fmt: skip
    axes[1].set(title=f"LIME, test row {position}", xlabel="weight")
    plt.tight_layout()
    plt.show()
    print(
        f"test row {position}: actual {y_test[position]}, predicted {prediction:.2f}; "
        f"SHAP and LIME share {row_agreement[position]:.0%} of their top 3 inputs"
    )
    # The row's values, with both views of each input in one table.
    display(shap_table.merge(lime_table, on="feature", how="left").round(3))

# %% [markdown]
# ## Is LIME stable?
#
# LIME draws random made-up rows each time, so a new seed can change the answer.
# This runs it once per seed and counts how many of the top 3 inputs each pair of runs
# shares. A mean near 1 is stable. Below about 0.7, do not trust the LIME view of that
# row.

# %%
stability_rows = []
for position in CONFIG["ROWS_TO_EXPLAIN"]:
    seed_pairs = explain.lime_stability(
        lambda seed, position=position: explain.lime_tabular_row(
            pipeline, X_train, X_test.iloc[position], num_samples=lime_samples, seed=seed
        ),
        seeds=range(settings.pick(3, CONFIG["LIME_SEEDS"])),
        top=3,
    )
    stability_rows.append({"test_row": position, "mean_agreement": seed_pairs["agreement"].mean(),
                           "lowest_agreement": seed_pairs["agreement"].min()})  # fmt: skip
stability = pd.DataFrame(stability_rows).set_index("test_row")
stability["verdict"] = np.where(stability["mean_agreement"] >= 0.7, "stable", "unstable")
stability.round(2)

# %% [markdown]
# ## Findings
#
# Write your findings from the numbers above. Cover each of these:
#
# * **Is the model worth explaining?** Compare its test ROC AUC with the dummy row.
# * **Top inputs.** Name the top SHAP inputs and say whether permutation importance
#   agrees. Name any input the two rank far apart. Do not rank inputs whose permutation
#   drop is within its spread.
# * **Single rows.** For each explained row, say what pushed it toward "yes" or "no".
#   Say whether SHAP and LIME agree.
# * **Stability.** If any LIME row is "unstable", say so and lean on SHAP for that row.
# * **Limits.** This explains the model, not the world. A large contribution is not a
#   cause. Inputs that move together share credit in ways that can mislead. Name the
#   pairs the link check printed (in the demo, `fare` and `class`).
