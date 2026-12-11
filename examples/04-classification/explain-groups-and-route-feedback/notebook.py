# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Explain groups and route feedback
#
# Two everyday questions. You have split employees into groups: what sets each group
# apart, and where does a new hire belong? You have a pile of user messages: which team
# should each one go to? One kind of model helps with both.
#
# XGBoost is a [gradient-boosting](../../../docs/glossary.md#fitting) method: it builds many small decision trees, each one
# fixing the mistakes of the ones before. A decision tree is a flowchart of yes/no
# questions learned from the data. XGBoost is often the strongest method for tables.
#
# But XGBoost is **supervised**. It learns from an answer column you give it, so it
# cannot find groups by itself. [Clustering](../../../docs/glossary.md#patterns-time-and-text) finds groups of similar rows without an
# answer column. XGBoost can then help in two ways, and this notebook shows both:
#
# 1. **Explain and reuse groups.** Find groups with k-means, a clustering method that
#    splits rows into k groups around k center points. Then train XGBoost to predict the
#    group. SHAP values on held-out rows show which columns mark out each group. The
#    model sorts new rows into groups straight away. Its accuracy on rows it never saw
#    shows whether the group borders can be re-drawn from the columns. It does not show
#    that the groups are real: part 1 runs the same steps on pure noise to prove the
#    point.
# 2. **Route feedback.** When past messages already have a label, such as "bug" or
#    "feature request", train a model on their words to label new messages. This answers
#    "send this request to the right team" without a large language model.
#
# **Data:** part 1 uses the IBM HR Analytics Employee Attrition sample (1,470 fictional
# employees created by IBM; not shared here). Part 2 uses the same VS Code issues as
# `examples/08-nlp/feedback-themes`: a year of bug reports and feature requests from
# users (not shared here). [FAST mode](../../../docs/glossary.md#data-and-set-up) runs use [stand-in data](../../../docs/glossary.md#data-and-set-up).

# %%
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    adjusted_rand_score,
    balanced_accuracy_score,
    confusion_matrix,
    recall_score,
    roc_auc_score,
    silhouette_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from dskit import device, explain, settings
from dskit._progress import plain_progress_bars
from dskit.cluster import segmentation
from dskit.data import load_dataset
from dskit.nlp import themes
from dskit.tabular import thresholds

pd.set_option("display.precision", 3)
plain_progress_bars()  # shap imports tqdm.auto: use plain progress bars, not widgets
TREES = settings.pick(60, 300)
# XGBoost trains on an NVIDIA GPU if there is one. It predicts on the CPU: that is fast
# enough here, and a GPU would warn about data on the wrong device.
DEVICE = device.pick("auto", "xgboost")  # DSKIT_DEVICE overrides "auto"

# %% [markdown]
# ## Part 1: explain and reuse groups
#
# First set aside 20% of employees as "new" employees. Everything is learned on the
# other 80%: the scaling, the groups, and the XGBoost model.

# %%
employees = load_dataset("employee_attrition")
columns = ["Age", "MonthlyIncome", "PercentSalaryHike", "YearsAtCompany"]
train, new = train_test_split(employees[columns], test_size=0.2, random_state=settings.SEED)

# Scaling stops income, which runs into thousands, from deciding the groups alone.
scaler = StandardScaler().fit(train)
kmeans = KMeans(n_clusters=4, n_init=20, random_state=settings.SEED)
train_groups = kmeans.fit_predict(scaler.transform(train)) + 1
new_groups = kmeans.predict(scaler.transform(new)) + 1

profile = train.groupby(train_groups).mean().round(0)
profile.insert(0, "employees", pd.Series(train_groups).value_counts().sort_index())
profile.index.name = "group"
profile

# %% [markdown]
# Why four groups? Two checks for each number of groups k. The [silhouette score](../../../docs/glossary.md#patterns-time-and-text) runs
# from -1 to 1: higher means more separate groups. Stability re-runs k-means on ten
# random 90% samples of the rows. It compares each result with the groups from all rows
# using the [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text) (ARI): 1 means the same groups, 0 means chance agreement.

# %%
scaled_train = pd.DataFrame(scaler.transform(train), columns=columns, index=train.index)
k_check = segmentation.silhouette_by_k(
    scaled_train, range(2, 7), n_init=20, random_state=settings.SEED
).set_index("k")
for k in k_check.index:
    full_groups = KMeans(n_clusters=k, n_init=20, random_state=settings.SEED).fit_predict(
        scaled_train
    )
    ari_scores = []
    for run in range(1, 11):
        run_rng = np.random.default_rng(settings.SEED + run)
        sample_size = int(0.9 * len(scaled_train))
        sample_rows = np.sort(run_rng.choice(len(scaled_train), sample_size, False))
        sample_groups = KMeans(
            n_clusters=k, n_init=20, random_state=settings.SEED + run
        ).fit_predict(scaled_train.iloc[sample_rows])
        ari_scores.append(adjusted_rand_score(full_groups[sample_rows], sample_groups))

    k_check.loc[k, "stability (mean ARI)"] = np.mean(ari_scores)
    k_check.loc[k, "stability (lowest ARI)"] = np.min(ari_scores)
k_check.round(3)

# %% [markdown]
# Now train XGBoost to predict the group from the same four columns. Trees split on raw
# values, so this model needs no scaling. The baseline always guesses the biggest group.
# A [baseline](../../../docs/glossary.md#splitting-and-validation) is the simplest guess, the score any real model has to beat.

# %%
booster = XGBClassifier(
    n_estimators=TREES, max_depth=3, learning_rate=0.1, n_jobs=2, random_state=settings.SEED,
    device=DEVICE,
)  # fmt: skip
booster.fit(train, train_groups - 1).set_params(device="cpu")
predicted = booster.predict(new) + 1
baseline = DummyClassifier(strategy="most_frequent").fit(train, train_groups)
print(f"Held-out accuracy, XGBoost:  {accuracy_score(new_groups, predicted):.1%}")
print(f"Held-out accuracy, baseline: {accuracy_score(new_groups, baseline.predict(new)):.1%}")

# %% [markdown]
# ### What defines each group? SHAP per group
#
# [SHAP](../../../docs/glossary.md#fitting) splits one prediction into a push from each
# column. The model gives each row a score for each group, and the group with the
# highest score wins. For one row, a base value plus the pushes adds up to that score.
#
# Everything here uses the held-out employees only, never the rows the model learned
# from. First, check that the pushes really add up to the model's score in all four
# groups.
#
# **Details:** The score is a softmax margin: a raw score for one group against
# the others, before it becomes a probability. A push of +1 raises
# a group's score by 1. That multiplies its odds against any other group at the same
# score by about 2.7. For tree models, SHAP takes "typical" from the trees themselves:
# how many training rows went down each branch. So no background rows are passed. The
# base value is the model's average score for that group over the training rows.

# %%
# The model numbers groups from 0; the tables number them from 1.
shap_for_group = {
    index + 1: explain.shap_values_for(booster, new, class_index=index)
    for index in range(kmeans.n_clusters)
}
unit = shap_for_group[1].output
shap_gap = max(explain.additivity_gap(result) for result in shap_for_group.values())
print(f"SHAP unit: {unit}; +1 multiplies the odds by e = {np.e:.1f}")
base_values = ", ".join(
    f"{group}: {float(result.base_value):+.2f}" for group, result in shap_for_group.items()
)
print("base value per group: " + base_values)
print(f"largest gap, base value + pushes vs model score, all groups: {shap_gap:.1e}")

# %% [markdown]
# For each group, take the held-out employees k-means put there. Average each column's
# push toward their own group. A long bar to the right means that column's values mark
# the group out. A bar to the left means the column argues against the group on average.

# %%
group_pushes = pd.DataFrame(
    {
        f"group {group}": explain.shap_by_group(result, new_groups)[group]
        for group, result in shap_for_group.items()
    }
).T
fig, axes = plt.subplots(1, len(group_pushes), figsize=(13, 3), sharex=True)
for ax, (group, pushes) in zip(axes, group_pushes.iterrows(), strict=True):
    bar_colors = np.where(pushes >= 0, "tab:red", "tab:blue")
    ax.barh(pushes.index, pushes.to_numpy(), color=bar_colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(group, fontweight="bold")
    ax.invert_yaxis()
axes[0].set_xlabel(f"mean push toward own group ({unit})")
fig.suptitle("What marks out each group (held-out employees)", fontweight="bold")
plt.tight_layout()
plt.show()
held_out_sizes = pd.Series(new_groups).value_counts().sort_index()
group_pushes.insert(0, "held-out employees", held_out_sizes.to_numpy())
group_pushes.round(2)

# %% [markdown]
# Some held-out groups are small. How sure are these means? Redraw each group's
# employees 1,000 times with repeats allowed and recompute the mean pushes. This is
# called a bootstrap: the redraws show how much a number could vary by luck. The table
# shows each group's top column and the gap to its second column. The intervals hold the
# middle 95% of the redrawn values. A gap interval above zero means the top column
# clearly leads.

# %%
push_rng = np.random.default_rng(settings.SEED)
push_rows = []
for group, result in shap_for_group.items():
    own_pushes = pd.DataFrame(result.values[new_groups == group], columns=columns)
    top_two = own_pushes.mean().sort_values(ascending=False).index[:2]

    # Each redraw keeps the mean push of the top two columns.
    redrawn = []
    for _ in range(1000):
        picks = push_rng.integers(0, len(own_pushes), len(own_pushes))
        redrawn.append(own_pushes.iloc[picks].mean()[top_two].to_numpy())
    redrawn = np.array(redrawn)

    top_low, top_high = np.percentile(redrawn[:, 0], [2.5, 97.5])
    gap_low, gap_high = np.percentile(redrawn[:, 0] - redrawn[:, 1], [2.5, 97.5])
    push_rows.append(
        {
            "group": group,
            "held-out employees": len(own_pushes),
            "top column": top_two[0],
            "top push": own_pushes[top_two[0]].mean(),
            "top push 95% interval": f"{top_low:.2f} to {top_high:.2f}",
            "second column": top_two[1],
            "gap to second": own_pushes[top_two[0]].mean() - own_pushes[top_two[1]].mean(),
            "gap 95% interval": f"{gap_low:.2f} to {gap_high:.2f}",
        }
    )
pd.DataFrame(push_rows).set_index("group").round(2)

# %% [markdown]
# Does SHAP's overall ranking match other ways to rank columns? Permutation importance
# shuffles one column in the held-out rows and measures the drop in accuracy. It does
# this 10 times; "sd" (standard deviation) is the spread of the drop over those shuffles. Gain is
# XGBoost's own count of how much each column improved its trees during training. A
# rank of 1 means most important.

# %%
mean_abs_by_group = [np.abs(result.values).mean(axis=0) for result in shap_for_group.values()]
shap_overall = np.mean(mean_abs_by_group, axis=0)
shuffled = permutation_importance(
    booster, new, new_groups - 1, scoring="accuracy", n_repeats=10, random_state=settings.SEED
)
ranking = pd.DataFrame(
    {
        "SHAP: mean |push|": shap_overall,
        "permutation: accuracy drop": shuffled.importances_mean,
        "gain share": booster.feature_importances_,
    },
    index=columns,
).sort_values("SHAP: mean |push|", ascending=False)
for column in list(ranking.columns):
    ranking[f"rank by {column.split(':')[0]}"] = ranking[column].rank(ascending=False).astype(int)
# The spread of the accuracy drop over the 10 shuffles: drops closer than this can swap.
ranking.insert(2, "permutation: sd", pd.Series(shuffled.importances_std, index=columns))
ranking.round(3)

# %% [markdown]
# Ten new employees, sorted into groups. "k-means group" is where k-means itself puts
# them. "XGBoost group" is the model's answer, and "how sure" is its probability.

# %%
group_proba = booster.predict_proba(new)
first_ten = new.head(10).copy()
first_ten["k-means group"] = new_groups[:10]
first_ten["XGBoost group"] = predicted[:10]
first_ten["how sure"] = group_proba[:10].max(axis=1).round(2)
first_ten

# %% [markdown]
# ### Does high agreement mean the groups are real?
#
# No. K-means always cuts the data into four regions with straight borders. A tree model
# can learn straight borders almost perfectly, whatever the data looks like. To see
# this, run the same steps on data with no groups at all. Uniform noise spreads points
# evenly in a box. Gaussian noise is one round cloud. Both have the same number of rows
# and columns as the employee table.
#
# The silhouette score is added as a second check, as in the table of k above.


# %%
def group_agreement(table: pd.DataFrame) -> dict:
    """Split, scale, find 4 k-means groups, then score XGBoost on the held-out rows."""
    fit_rows, held_out = train_test_split(table, test_size=0.2, random_state=settings.SEED)
    table_scaler = StandardScaler().fit(fit_rows)
    clusterer = KMeans(n_clusters=4, n_init=20, random_state=settings.SEED)
    fit_groups = clusterer.fit_predict(table_scaler.transform(fit_rows))
    held_groups = clusterer.predict(table_scaler.transform(held_out))

    model = XGBClassifier(
        n_estimators=TREES, max_depth=3, learning_rate=0.1, n_jobs=2, random_state=settings.SEED,
        device=DEVICE,
    )  # fmt: skip
    model.fit(fit_rows, fit_groups).set_params(device="cpu")

    largest = pd.Series(fit_groups).value_counts().idxmax()
    return {
        "XGBoost agreement": accuracy_score(held_groups, model.predict(held_out)),
        "baseline (biggest group)": float(np.mean(held_groups == largest)),
        "silhouette": silhouette_score(table_scaler.transform(fit_rows), fit_groups),
    }


noise_rng = np.random.default_rng(settings.SEED)
shape = employees[columns].shape
noise_check = pd.DataFrame(
    {
        "employees": group_agreement(employees[columns]),
        "uniform noise": group_agreement(
            pd.DataFrame(noise_rng.uniform(size=shape), columns=columns)
        ),
        "Gaussian noise": group_agreement(
            pd.DataFrame(noise_rng.normal(size=shape), columns=columns)
        ),
    }
).T
noise_check

# %% [markdown]
# ## Part 2: route feedback to the right team
#
# Each issue says whether it is a bug report or a feature request. Most people pick this
# themselves in VS Code's issue form. In a support team, bugs would go to engineers and
# feature requests to the product team. That line is removed from the text. Some
# people also write the label in their own words, such as "Feature request: add ...".
# Those label words are removed too, so the models have to learn the label from the
# rest of the text.
#
# Issues with neither label ("other": questions, chat problems, test posts) are left out.
# A router in use would also receive those, so every score below holds only for issues
# that turn out to be one of the two labels. The models learn from the first six months
# and are tested on the last six. The FAST mode stand-in data has made-up labels such as "App"
# and "Billing".

# %%
feedback = load_dataset("customer_feedback")
is_other = feedback["category"] == "other"
print("issues left out for having neither label, by half of the year:")
print(is_other.groupby(feedback["period"]).agg(["sum", "mean"]).round(3).to_string())
feedback = feedback[~is_other].copy()
print(feedback["category"].value_counts().to_string())

# Remove the label words themselves, such as "feature request" or "bugs".
for label in feedback["category"].unique():
    label_words = r"[\s_-]*".join(re.escape(word) for word in label.split())
    pattern = rf"\b{label_words}s?\b"
    found = feedback["text"].str.contains(pattern, case=False, regex=True)
    share = (100 * found.groupby(feedback["category"]).mean()).round(1)
    print(f"{label!r} removed; % of texts it was in, by label: {share.to_dict()}")
    feedback["text"] = feedback["text"].str.replace(pattern, " ", case=False, regex=True)

older = feedback[feedback["period"] == "earlier"]
newer = feedback[feedback["period"] == "later"]
print(f"{len(older):,} older messages to learn from, {len(newer):,} newer ones to test on")

# The rarest label is the one a router most often misses ("feature request" here).
rare = older["category"].value_counts().idxmin()
print(
    f"share of {rare}: {(older['category'] == rare).mean():.1%} in older months, "
    f"{(newer['category'] == rare).mean():.1%} in newer months"
)

# The word weights are learned from the older messages only, so nothing leaks from the test.
x_older, vectorizer = themes.tfidf_features(older["text"])
x_newer = vectorizer.transform(newer["text"])
labels = LabelEncoder().fit(feedback["category"])
y_older, y_newer = labels.transform(older["category"]), labels.transform(newer["category"])
rare_code = int(labels.transform([rare])[0])
print(f"{x_older.shape[1]:,} words and phrases used as features")

# %% [markdown]
# Two models will be compared with a baseline:
#
# * **baseline:** always predicts the most common label;
# * **logistic regression:** one weight per word for each label;
# * **XGBoost:** many small trees over the words.
#
# The words become numbers with [TF-IDF](../../../docs/glossary.md#patterns-time-and-text) (term frequency, inverse document frequency). A
# word counts more when it is frequent in a message, and less when it is common in all
# messages.
#
# Bug reports far outnumber feature requests. This is [class imbalance](../../../docs/glossary.md#data-and-set-up). A model that
# always says "bug" would look accurate and be useless. So both models give the rarer
# label more weight while they learn ("balanced" [class weights](../../../docs/glossary.md#scores-for-predicting-categories)). The score is
# **[balanced accuracy](../../../docs/glossary.md#scores-for-predicting-categories)**: the average of the recall for each label.
# [Recall](../../../docs/glossary.md#scores-for-predicting-categories) (also called sensitivity) is the share of a
# label's messages that the model sends to it. A model that guesses scores 1 divided by
# the number of labels.
#
# With 5,000 word features, both models can learn the older issues by heart. This is
# [overfitting](../../../docs/glossary.md#fitting): good scores on the examples studied, worse ones on new messages.
# So first tune them with 5-fold [cross-validation](../../../docs/glossary.md#splitting-and-validation) on the older months only. The older issues are
# split into five folds, and each fold takes a turn as the check set. Each fold learns
# its own TF-IDF words from its training part, so the held-out fold stays unseen. The
# newer months are kept for one final comparison.
#
# The settings tried: for logistic regression, C (see the comment in the code). For
# XGBoost, depth is how many questions each tree may ask, and rate (the learning rate)
# is how strongly each new tree corrects the earlier ones.

# %%
folds = []
splitter = StratifiedKFold(n_splits=settings.CV_FOLDS, shuffle=True, random_state=settings.SEED)
for fit_idx, check_idx in splitter.split(older, y_older):
    x_fit, fold_vectorizer = themes.tfidf_features(older["text"].iloc[fit_idx])
    x_check = fold_vectorizer.transform(older["text"].iloc[check_idx])
    folds.append((fit_idx, check_idx, x_fit, x_check))


def fit_weighted(model, x, y):
    """Fit with balanced weights: a class weight for logistic, sample weights for XGBoost."""
    if isinstance(model, XGBClassifier):
        weights = compute_sample_weight("balanced", y)
        return model.fit(x, y, sample_weight=weights).set_params(device="cpu")
    return model.fit(x, y)


def cross_validate(make_model) -> tuple[list[float], np.ndarray]:
    """Balanced accuracy on each held-out fold, and the out-of-fold probabilities."""
    scores, out_of_fold = [], np.zeros((len(y_older), len(labels.classes_)))
    for fit_idx, check_idx, x_fit, x_check in folds:
        model = fit_weighted(make_model(), x_fit, y_older[fit_idx])
        out_of_fold[check_idx] = model.predict_proba(x_check)
        scores.append(balanced_accuracy_score(y_older[check_idx], model.predict(x_check)))
    return scores, out_of_fold


def make_logistic(c_value: float):
    return lambda: LogisticRegression(C=c_value, max_iter=2000, class_weight="balanced")


def make_xgboost(depth: int, rate: float, trees: int):
    return lambda: XGBClassifier(
        n_estimators=trees,
        max_depth=depth,
        learning_rate=rate,
        tree_method="hist",
        n_jobs=4,
        random_state=settings.SEED,
        device=DEVICE,
    )


# C is the inverse of the penalty on large word weights (regularization):
# a smaller C means a simpler model that memorizes less.
candidates = {
    ("logistic regression", f"C={c_value}"): make_logistic(c_value)
    for c_value in (0.1, 0.3, 1, 3, 10)
}
for depth in (2, 6):
    for rate in (0.05, 0.2):
        for trees in settings.pick((30,), (100, 300)):
            setting = f"depth={depth}, rate={rate}, trees={trees}"
            candidates[("XGBoost", setting)] = make_xgboost(depth, rate, trees)

cv_rows, out_of_fold = [], {}
for (family, setting), make_model in candidates.items():
    scores, out_of_fold[(family, setting)] = cross_validate(make_model)
    cv_rows.append({"model": family, "setting": setting, "CV mean": np.mean(scores),
                    "CV spread (sd)": np.std(scores)})  # fmt: skip
tuning = pd.DataFrame(cv_rows).set_index(["model", "setting"])
best_setting = tuning.groupby(level="model")["CV mean"].idxmax()
tuning.round(3)

# %% [markdown]
# Now each family's best setting learns from all the older months. It is scored once on
# the newer months. "Train" is balanced accuracy on the older issues it learned from. A
# big gap between train and CV means the model memorizes. [ROC AUC](../../../docs/glossary.md#scores-for-predicting-categories) (area under the
# receiver operating characteristic curve) asks how well the model ranks the rare label
# above the rest, whatever cut-off you use. It is the chance that a random rare-label
# message scores above a random other one. It runs from 0.5 (chance) to 1.

# %%
models = {"baseline": DummyClassifier(strategy="most_frequent")}
models.update({family: candidates[key]() for family, key in best_setting.items()})
routed, newer_proba, result_rows = {}, {}, []
for name, model in models.items():
    fit_weighted(model, x_older, y_older)
    routed[name] = model.predict(x_newer)
    newer_proba[name] = model.predict_proba(x_newer)

    # The baseline has no tuning row, so it gets chance-level CV numbers.
    cv_result = tuning.loc[best_setting[name]] if name in best_setting else None
    result_rows.append(
        {
            "model": name,
            "setting": best_setting[name][1] if cv_result is not None else "",
            "train": balanced_accuracy_score(y_older, model.predict(x_older)),
            "CV mean": cv_result["CV mean"] if cv_result is not None else 0.5,
            "CV spread (sd)": cv_result["CV spread (sd)"] if cv_result is not None else 0.0,
            "newer: accuracy": accuracy_score(y_newer, routed[name]),
            "newer: balanced accuracy": balanced_accuracy_score(y_newer, routed[name]),
            "newer: lowest recall": recall_score(y_newer, routed[name], average=None).min(),
            "newer: ROC AUC": roc_auc_score(y_newer == rare_code, newer_proba[name][:, rare_code]),
        }
    )
pd.DataFrame(result_rows).set_index("model")

# %% [markdown]
# Is the gap between the two models real, or luck in which issues landed in the test
# months? A bootstrap answers this again. Redraw the test issues at random 2,000 times, with
# repeats allowed. Each time, recompute the balanced-accuracy gap. The middle 95% of
# those gaps is the interval. If it covers zero, the test cannot tell the models apart.

# %%
boot_rng = np.random.default_rng(settings.SEED)
gaps = []
for _ in range(2000):
    redraw = boot_rng.integers(0, len(y_newer), len(y_newer))
    gaps.append(
        balanced_accuracy_score(y_newer[redraw], routed["logistic regression"][redraw])
        - balanced_accuracy_score(y_newer[redraw], routed["XGBoost"][redraw])
    )

logistic_score = balanced_accuracy_score(y_newer, routed["logistic regression"])
xgboost_score = balanced_accuracy_score(y_newer, routed["XGBoost"])
gap = logistic_score - xgboost_score
low, high = np.percentile(gaps, [2.5, 97.5])
print(
    f"balanced accuracy, logistic minus XGBoost: {gap:+.3f} (95% interval {low:+.3f} to {high:+.3f})"
)

# %% [markdown]
# Recall per label: of the messages that really belong to a label, the share the model
# sent there. These use each model's own default choice: the label with the highest
# probability.

# %%
recall = pd.DataFrame(
    {
        name: recall_score(y_newer, routed[name], average=None)
        for name in models
        if name != "baseline"
    },
    index=labels.classes_,
)
recall.round(2)

# %% [markdown]
# ### Choose the cut-off for the rare label
#
# A message goes to the rare label's team when its score is at or above a cut-off. The
# score is the model's probability output, but the models were trained with balanced
# weights, which count each rare message for more. So the score runs higher than the
# real chance of the rare label: read it as a score, not as a chance. A lower cut-off
# finds more of those messages but sends more of the others there by mistake. The
# cut-off is chosen on the out-of-fold scores from the older months, never on the newer
# ones. The stated cost: a missed feature request costs
# 3, because it sits unseen with engineers. A bug sent to the product team costs 1,
# because someone soon re-routes it. The cut-off with the lowest total cost wins.
#
# The table shows the cut-offs from 0.2 to 0.7 for the chosen model, logistic
# regression. "Found" is the recall of the rare label. "Others sent there" is the share
# of the other messages routed to it by mistake. The table uses the older months only.
# The newer months are scored once, at the chosen cut-off.

# %%
COST_MISSED, COST_WRONGLY_SENT = 3, 1
chosen_model = "logistic regression"
cv_proba = out_of_fold[best_setting[chosen_model]][:, rare_code]
cv_table = thresholds.threshold_table(y_older, cv_proba, pos_label=rare_code)
cv_table["cost"] = COST_MISSED * cv_table["fn"] + COST_WRONGLY_SENT * cv_table["fp"]
cut_off = float(cv_table.loc[cv_table["cost"].idxmin(), "threshold"])
cut_offs = pd.DataFrame(
    {
        "threshold": cv_table["threshold"],
        "older (CV): found": cv_table["recall"],
        "older (CV): others sent there": cv_table["fpr"],
        "older (CV): cost": cv_table["cost"],
    }
).set_index("threshold")
print(f"chosen cut-off for {rare}: {cut_off:.2f} (lowest cost on the older months)")
cut_offs.loc[0.2:0.7].round(3)

# %% [markdown]
# Route the newer messages with that cut-off. Messages below it go to the most likely
# of the other labels.

# %%
# Hide the rare label so argmax picks the most likely of the others.
other_proba = newer_proba[chosen_model].copy()
other_proba[:, rare_code] = -1
routed["chosen cut-off"] = np.where(
    newer_proba[chosen_model][:, rare_code] >= cut_off, rare_code, other_proba.argmax(axis=1)
)
chosen_recall = pd.Series(
    recall_score(y_newer, routed["chosen cut-off"], average=None), index=labels.classes_
)
print(f"Recall on the newer months at cut-off {cut_off:.2f}:")
print(chosen_recall.round(2).to_string())
wrongly_sent = (routed["chosen cut-off"][y_newer != rare_code] == rare_code).mean()
print(f"other messages sent to {rare} by mistake: {wrongly_sent:.1%}")

# %% [markdown]
# Where do the mistakes go? This [confusion matrix](../../../docs/glossary.md#scores-for-predicting-categories) is a table of right and wrong
# answers.
# Rows are the true label, columns the label chosen by logistic regression at the chosen
# cut-off. Each row adds up to 100%.

# %%
matrix = confusion_matrix(y_newer, routed["chosen cut-off"], normalize="true")
fig, ax = plt.subplots(figsize=(8, 6.5))
ax.imshow(matrix, cmap="Blues")
ax.set_xticks(range(len(labels.classes_)), labels.classes_, rotation=45, ha="right")
ax.set_yticks(range(len(labels.classes_)), labels.classes_)
for row, col in np.ndindex(matrix.shape):
    ax.text(col, row, f"{matrix[row, col]:.0%}", ha="center", va="center", fontsize=8)
ax.set_title(f"Where messages were sent ({chosen_model}, cut-off {cut_off:.2f})", fontweight="bold")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Which words pushed the routing? LIME on a few newer issues
#
# [LIME](../../../docs/glossary.md#fitting) explains one message at a time.
# It drops words at random and watches how the score for "feature request" moves. Then
# it fits a small straight-line model to those changes. Its weights are on the score's
# scale: +0.05 means the word adds about 0.05 to that score. The score comes from a
# model trained with balanced weights, so it runs higher than the real chance.
#
# Three newer issues, each 60 words or fewer: the clearest feature request, the
# clearest bug, and a feature request the router missed. Their text is not shown here.
# LIME is random, so each one runs with five seeds. Stability is the share of the top 5
# words two runs have in common, averaged over pairs of runs. It ignores order: a
# stability of 1 means the same 5 words, not the same ranking. Two more columns check
# the order: is the top word the same in every run, and is the whole top 5? LIME on
# XGBoost also runs with the same five seeds, for comparison.

# %%
LIME_SAMPLES = settings.pick(200, 1000)
router = models[chosen_model]
coefficients = router.coef_
# Two labels: one row of weights, for the second label. Flip it when the rare label is first.
towards_rare = (
    coefficients[0] * (1 if rare_code == 1 else -1)
    if coefficients.shape[0] == 1
    else coefficients[rare_code]
)


def route_proba(texts):
    return router.predict_proba(vectorizer.transform(texts))


def xgboost_proba(texts):
    return models["XGBoost"].predict_proba(vectorizer.transform(texts))


rare_proba = newer_proba[chosen_model][:, rare_code]
is_rare = y_newer == rare_code
is_short = newer["text"].str.split().str.len().to_numpy() <= 60
short_rare = is_short & is_rare
short_other = is_short & ~is_rare
missed = short_rare & (rare_proba < cut_off)

# Each case is the row number of one newer issue.
cases = {}
if short_rare.any():
    cases[f"clearest {rare}"] = np.flatnonzero(short_rare)[rare_proba[short_rare].argmax()]
if short_other.any():
    cases["clearest other"] = np.flatnonzero(short_other)[rare_proba[short_other].argmin()]
if missed.any():
    cases[f"missed {rare}"] = np.flatnonzero(missed)[rare_proba[missed].argmin()]

lime_tables, summary = {}, []
for case, row in cases.items():
    text = newer["text"].iloc[row]
    runs = {}

    def explain_once(seed, text=text, runs=runs):
        runs[seed] = explain.lime_text(route_proba, text, class_index=rare_code,
                                       num_features=8, num_samples=LIME_SAMPLES, seed=seed)  # fmt: skip
        return runs[seed]

    stability = explain.lime_stability(explain_once, seeds=range(5), top=5)
    table = runs[0].copy()
    vocab_index = table["word"].str.lower().map(vectorizer.vocabulary_)
    table["model coefficient"] = [
        towards_rare[int(word_index)] if pd.notna(word_index) else np.nan
        for word_index in vocab_index
    ]
    lime_tables[case] = table
    xgb_runs = {}

    def explain_xgboost(seed, text=text, xgb_runs=xgb_runs):
        xgb_runs[seed] = explain.lime_text(xgboost_proba, text, class_index=rare_code,
                                           num_features=8, num_samples=LIME_SAMPLES, seed=seed)  # fmt: skip
        return xgb_runs[seed]

    xgb_stability = explain.lime_stability(explain_xgboost, seeds=range(5), top=5)
    # Share of the logistic model's top 5 words that XGBoost also has, seed by seed.
    shared_with_xgb = [
        explain.top_inputs_agree(runs[seed], xgb_runs[seed], top=5, column="word") for seed in runs
    ]
    in_vocab = table.dropna(subset=["model coefficient"])
    top_words = {run["word"].iloc[0] for run in runs.values()}
    top_fives = {tuple(run["word"].head(5)) for run in runs.values()}
    summary.append(
        {
            "issue": case,
            "true label": labels.classes_[y_newer[row]],
            f"score for {rare}": rare_proba[row],
            "LIME stability (top 5)": stability["agreement"].mean(),
            "lowest pair": stability["agreement"].min(),
            "same top word, all seeds": len(top_words) == 1,
            "same top 5 order, all seeds": len(top_fives) == 1,
            "same sign as coefficient": np.mean(
                np.sign(in_vocab["weight"]) == np.sign(in_vocab["model coefficient"])
            ),
            "XGBoost LIME stability (top 5)": xgb_stability["agreement"].mean(),
            "XGBoost top 5 shared: mean": np.mean(shared_with_xgb),
            "XGBoost top 5 shared: range": f"{min(shared_with_xgb):.1f} to {max(shared_with_xgb):.1f}",
        }
    )
pd.DataFrame(summary).set_index("issue").round(2)

# %% [markdown]
# The words for each issue. Bars to the right push the issue toward "feature request",
# bars to the left toward the other label. The table puts LIME's weight next to the logistic
# model's own coefficient for the same word. A blank coefficient means the word is not
# one of the model's features (a stop word or a rare word), so it cannot have pushed.

# %%
fig, axes = plt.subplots(1, len(lime_tables), figsize=(13, 3.5))
axes = np.atleast_1d(axes)
for ax, (case, table) in zip(axes, lime_tables.items(), strict=True):
    bar_colors = np.where(table["weight"] >= 0, "tab:red", "tab:blue")
    ax.barh(table["word"], table["weight"], color=bar_colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(case, fontweight="bold")
    ax.invert_yaxis()
    ax.set_xlabel(f"LIME weight (score for {rare})")
plt.tight_layout()
plt.show()
pd.concat(lime_tables, names=["issue", "rank"]).round(3)

# %% [markdown]
# ## Findings
#
# Part 1, groups:
#
# * **XGBoost can re-draw the groups, but that does not make them real.** It puts 98.0%
#   of new employees in the same group as k-means, against 51.7% for always guessing the
#   biggest group. The same steps give 92.9% on uniform noise and 90.1% on Gaussian
#   noise. So high agreement only shows the borders can be learned from the four
#   columns.
# * **The groups have only a little more structure than noise.** The silhouette score
#   (how well separated the groups are, from -1 to 1) is 0.304, against 0.192 and 0.173
#   for noise. Treat the groups as a convenient way to split employees, not as natural
#   kinds of people.
# * **Four groups is a choice, not a finding.** Two groups score the highest silhouette,
#   0.372, against 0.304 for four. Four is kept because it also splits employees by
#   raise size and by long service. Use two if HR only needs a coarse split.
# * **SHAP's pushes add up, so the explanations match the model.** The largest gap
#   between base value plus pushes and the model's score is 8.6e-06, in all four groups.
#   Pushes are in the model's score (softmax margin), on the held-out employees: +1
#   multiplies a group's odds against another group at the same score by about 2.7.
# * **Each group has one clear marker.** The largest mean pushes are salary raise for
#   group 1 (2.99: big raises, 20%), years at the company for group 2 (5.09: about 21
#   years) and age for group 4 (3.05: mean age 50). Group 3's largest push is age
#   (2.18), which sets it apart from the older groups 2 and 4, not from group 1, which
#   is about as young. A mean push compares a group with the average employee, not with
#   each other group.
# * **Only the top column per group is firm.** The held-out groups are small (64, 29,
#   152, and 49 employees), but on 1,000 redraws each top column still leads its second,
#   with the narrowest gap group 3's, 0.62 to 1.18. Do not read the order of the smaller
#   pushes.
# * **K-means draws nearly the same borders on 90% samples.** The mean ARI is 0.980 and
#   the lowest 0.956, where 1 means the same groups and 0 chance. Once HR agrees on the
#   groups, a small model can sort each new hire into one on day one. Stable borders do
#   not mean real groups.
# * **SHAP and permutation importance mostly agree on the ranking.** Age and raise lead
#   on both, with SHAP values that nearly tie (1.906 and 1.899), and the two methods
#   swap them. Income and years tie for third on permutation importance: 0.130 and
#   0.129, with sd 0.019 and 0.008.
# * **Gain ranks the columns differently.** Gain ranks years second (0.298), where SHAP
#   and permutation importance rank it fourth. Years matter for group 2 only, so they
#   count for less across all employees.
# * **This explains the model, not the world.** A push is not a cause, and in the group
#   table high income comes with older age or long service. Inputs that move together
#   share credit in ways that can mislead. Here SHAP explains how the model re-draws the
#   k-means borders, nothing more.
#
# Part 2, routing:
#
# * **The scores hold only for issues that are a bug or a feature request.** Issues with
#   neither label are left out: 1,011 of the older half (34.2%) and 1,592 of the newer
#   half (52.4%). A router in use would receive those too.
# * **Label words are removed, so the models must learn from the rest of the text.** The
#   words "feature request" appear in 11.9% of feature requests. Without removing them,
#   a model could score well by spotting the label itself.
# * **Both models are tuned on the older months first.** Cross-validation picks C=0.3
#   for logistic regression (0.800, spread 0.030) and depth 2, rate 0.2, and 100 trees
#   for XGBoost (0.780, spread 0.028), against 0.500 for the baseline. Train scores are
#   higher, 0.936 and 0.922, so some memorizing remains.
# * **On the newer months the tuned models tie.** Balanced accuracy is 0.757 for
#   logistic regression and 0.752 for XGBoost, against 0.500 for the baseline. So each
#   model finds about three quarters of each label's messages, on average. The gap is
#   +0.005, with a 95% bootstrap interval of -0.027 to +0.036, which covers zero, so the
#   test cannot tell them apart.
# * **They also rank the rare label about equally well.** ROC AUC is 0.826 for logistic
#   regression and 0.822 for XGBoost, against 0.500 for the baseline. Both balanced
#   accuracies sit below their CV scores.
# * **Feature requests are rarer in the older months.** They are 12.2% of older issues
#   and 19.5% of newer ones. A cut-off tuned on one mix can behave differently on
#   another.
# * **The cut-off 0.55 has the lowest cost on the older months.** With a missed feature
#   request costing 3 and a misrouted bug 1, the cost is 404 at 0.55 and 407 at 0.50,
#   nearly a tie. On the newer months 0.55 finds 54% of feature requests and 88% of
#   bugs. It sends 12.1% of bugs to the product team, against 3.8% on the older months.
# * **A lower cut-off trades misrouted messages for found requests.** On the older
#   months, out of fold, a cut-off of 0.50 finds 72.6% of feature requests, against
#   52.3% at 0.55. The price is sending 12.4% of the other messages to the product
#   team, against 3.8%. The newer months were not used to compare cut-offs.
# * **LIME shows which words push three newer issues.** For the clearest feature
#   request, "option" pushes most (+0.154 on the score for a feature request), then
#   "Add" and "setting". For the clearest bug, "Error", "failed", and "request" push
#   toward bug. The missed feature request is pushed to bug by "error" (-0.068).
# * **The top word is firm, and the next four are a set, not a ranking.** All five seeds
#   give the same top 5 words for each issue (stability 1.0), but stability ignores
#   order. The top word is the same in every seed, while words 2 to 5 swap places for
#   all three issues. Read them as pushes of similar size.
# * **LIME mostly agrees with the logistic model's own coefficients.** LIME's weight has
#   the same sign as the word's coefficient for a share of 0.88, 1.00, and 0.57 of the
#   words. The disagreements are words LIME gives little weight, at most 0.019
#   ("occured"). Dropping a word also rescales the other word weights in that text, so a
#   sign can flip.
# * **LIME on XGBoost is less stable.** Over the same five seeds its stability is 0.84,
#   0.86, and 0.52, against 1.0 for the logistic model. Its top 5 shares 0.6 of the
#   logistic model's top 5 for each issue, on average.
# * **These explain the model, not the world.** A word is a sign the model reads, not a
#   cause. Words that appear together share credit.
# * **For a decision, pick logistic regression.** It ties with XGBoost, and each word
#   has one weight you can read. At the chosen cut-off it misses about half the feature
#   requests, and a lower cut-off sends far more bugs to the product team, so choose
#   with the team's real costs. The share of feature requests moves from 12.2% to 19.5%,
#   so re-check the cut-off on fresh labeled issues, and decide what to do with messages
#   that are neither label.
#
# ## Reuse
#
# * Template: `templates/04-classification/explain_groups.py`
# * Functions: `xgboost.XGBClassifier`, `dskit.nlp.themes.tfidf_features`,
#   `dskit.explain.shap_values_for`, `dskit.explain.shap_by_group`,
#   `dskit.explain.lime_text`, `dskit.explain.lime_stability`,
#   `dskit.tabular.thresholds.threshold_table`, `dskit.cluster.segmentation.silhouette_by_k`.
