# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Explain groups template
#
# What sets each group apart, and which group does a new row belong to? You might want
# to describe customer segments in plain words, or send each incoming message to the
# right team. This [template](../../docs/glossary.md#data-and-set-up) is a notebook you
# copy and point at your own data. It trains a model to tell the groups apart, then
# reads off what it relies on. A model trained to mimic groups like this is called a
# surrogate model.
#
# The model is [XGBoost](../../docs/glossary.md#fitting). It builds many small decision
# trees, each one fixing the mistakes of the ones before. XGBoost needs a group column
# to learn from. It cannot find groups by itself. The group can be a column you already
# have, such as a team or product. Or k-means can find groups for you
# ([clustering](../../docs/glossary.md#patterns-time-and-text)). K-means splits rows
# into a set number of groups of similar rows.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Set your file, the feature columns, and the group column (or how many
# groups to find). Then run top to bottom. The demo finds three groups of penguins and
# explains them.
#
# The steps:
# 1. Get the groups: from `GROUP_COLUMN`, or from k-means on `FEATURES`.
# 2. Hold back 20% of rows as new rows.
# 3. Train XGBoost and compare it with a
#    [baseline](../../docs/glossary.md#splitting-and-validation) that always guesses the
#    biggest group.
# 4. Show [recall](../../docs/glossary.md#scores-for-predicting-categories) per group
#    (the share of each group's rows it sorts correctly). With `TEXT_COLUMN`, also show
#    the words that help most for each group.
# 5. Optional: [SHAP](../../docs/glossary.md#fitting) per group on the new rows
#    (`EXPLAIN` in `CONFIG`). SHAP splits each prediction into a push from each feature.
#    It works with number features only.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/04-classification/explain-groups-and-route-feedback/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "penguins",
    # Number columns that describe each row. Set to None when you use TEXT_COLUMN
    # instead.
    "FEATURES": ["bill_length_mm", "bill_depth_mm", "flipper_length_mm", "body_mass_g"],
    # A text column to learn from instead of FEATURES, such as a message body. Each word
    # becomes a feature. Leave None for number features.
    "TEXT_COLUMN": None,
    # The column that holds the group, such as a team name. None lets k-means find
    # N_GROUPS groups in FEATURES.
    "GROUP_COLUMN": None,
    # How many groups k-means should find. Used only when GROUP_COLUMN is None.
    "N_GROUPS": 3,
    # True adds the optional SHAP-per-group section at the end. It needs FEATURES, not
    # TEXT_COLUMN. Set to False for a shorter run.
    "EXPLAIN": True,
    # "auto" trains XGBoost on an NVIDIA GPU if there is one, else the CPU.
    # The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
}

# %%
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from xgboost import XGBClassifier

from dskit import device, settings
from dskit.data import load_table
from dskit.data.validation import check_columns
from dskit.nlp import themes

DEVICE = device.pick(CONFIG["DEVICE"], "xgboost")

required_columns = [CONFIG["TEXT_COLUMN"]] if CONFIG["TEXT_COLUMN"] else list(CONFIG["FEATURES"])
df = load_table(CONFIG["DATA"])
check_columns(df, required_columns, CONFIG["GROUP_COLUMN"])
if CONFIG["GROUP_COLUMN"]:
    # A row with no group can neither teach the model nor check it.
    required_columns.append(CONFIG["GROUP_COLUMN"])
n_loaded = len(df)
df = df.dropna(subset=required_columns).reset_index(drop=True)
print(f"{n_loaded - len(df):,} of {n_loaded:,} rows dropped for a gap in {required_columns}")

group_labels = None
if CONFIG["GROUP_COLUMN"]:
    group_labels = df[CONFIG["GROUP_COLUMN"]].astype(str)
    sizes = group_labels.value_counts()
    if sizes.min() < 2:
        raise ValueError(
            f"These groups have one row each: {sizes[sizes < 2].index.tolist()}. "
            "A group needs at least 2 rows, one to learn from and one to check. "
            "Merge each into another group, or remove its row."
        )
# With a group column, each group keeps its share in both parts of the split.
train_rows, new_rows = train_test_split(
    df, test_size=0.2, stratify=group_labels, random_state=settings.SEED
)

if CONFIG["TEXT_COLUMN"]:
    x_train, vectorizer = themes.tfidf_features(train_rows[CONFIG["TEXT_COLUMN"]].astype(str))
    x_new = vectorizer.transform(new_rows[CONFIG["TEXT_COLUMN"]].astype(str))
    feature_names = vectorizer.get_feature_names_out()
else:
    x_train = train_rows[CONFIG["FEATURES"]]
    x_new = new_rows[CONFIG["FEATURES"]]
    feature_names = CONFIG["FEATURES"]

if CONFIG["GROUP_COLUMN"]:
    encoder = LabelEncoder().fit(df[CONFIG["GROUP_COLUMN"]].astype(str))
    y_train = encoder.transform(train_rows[CONFIG["GROUP_COLUMN"]].astype(str))
    y_new = encoder.transform(new_rows[CONFIG["GROUP_COLUMN"]].astype(str))
    groups = list(encoder.classes_)
else:
    # Groups are learned on the training rows only, so the new rows stay unseen.
    if CONFIG["TEXT_COLUMN"]:
        # Text features are already on one scale, and a sparse table cannot be centered.
        cluster_train, cluster_new = x_train, x_new
    else:
        scaler = StandardScaler().fit(x_train)
        cluster_train, cluster_new = scaler.transform(x_train), scaler.transform(x_new)
    kmeans = KMeans(n_clusters=CONFIG["N_GROUPS"], n_init=20, random_state=settings.SEED)
    y_train = kmeans.fit_predict(cluster_train)
    y_new = kmeans.predict(cluster_new)
    groups = [f"group {i + 1}" for i in range(CONFIG["N_GROUPS"])]
print(f"{len(train_rows):,} rows to learn from, {len(new_rows):,} new rows, {len(groups)} groups")

# %% [markdown]
# ## How well can the groups be learned?
#
# [Accuracy](../../docs/glossary.md#scores-for-predicting-categories) is the share of
# new rows put in the right group. With a `GROUP_COLUMN`, high accuracy on the new rows
# means the groups have clear edges. Accuracy close to the baseline means the column is
# hard to predict from these features.
#
# With k-means groups, a high score proves nothing about real groups. K-means draws
# sharp borders even through pure noise, so XGBoost can always learn them. To test
# whether the k-means groups are real, run the clustering checks in `docs/pitfalls.md`
# ("Clustering always returns groups").

# %%
booster = XGBClassifier(
    n_estimators=settings.pick(60, 300), max_depth=4, learning_rate=0.1, n_jobs=2,
    random_state=settings.SEED, device=DEVICE,
)  # fmt: skip
booster.fit(x_train, y_train)
booster.set_params(device="cpu")  # predicting is fast on the CPU, and a GPU would warn
predicted = booster.predict(x_new)

baseline = DummyClassifier(strategy="most_frequent").fit(x_train, y_train)
print(f"accuracy on new rows: XGBoost {accuracy_score(y_new, predicted):.1%}, "
      f"baseline {accuracy_score(y_new, baseline.predict(x_new)):.1%}")  # fmt: skip

pd.Series(recall_score(y_new, predicted, average=None, labels=range(len(groups))),
          index=groups, name="recall").round(2)  # fmt: skip

# %% [markdown]
# ## What defines each group?
#
# This table runs only with `TEXT_COLUMN`. With number features, the SHAP section below
# answers the question. For each group a small model learns "this group or not". The
# table shows the (up to) five words that help most. The number is each word's share of
# the model's total gain, how much its splits improved the model's guesses.

# %%
gain_table = None
if CONFIG["TEXT_COLUMN"]:
    top_n = min(5, len(feature_names))
    top_words_by_group = {}
    for label, group in enumerate(groups):
        one_vs_rest = XGBClassifier(n_estimators=settings.pick(30, 100), max_depth=3, n_jobs=2,
                                    random_state=settings.SEED, device=DEVICE)  # fmt: skip
        one_vs_rest.fit(x_train, (y_train == label).astype(int))
        gains = pd.Series(one_vs_rest.feature_importances_, index=feature_names)
        top_words = gains.nlargest(top_n)
        top_words_by_group[group] = [f"{word} ({gain:.2f})" for word, gain in top_words.items()]
    ranks = [f"#{i + 1}" for i in range(top_n)]
    gain_table = pd.DataFrame(top_words_by_group, index=ranks).T
gain_table

# %% [markdown]
# ## Explain each group with SHAP (optional)
#
# Set `EXPLAIN` to `False` in `CONFIG` to skip this section. SHAP splits each
# prediction into a push from each feature. The pushes are in the model's own score
# for a group, not in probability. A push of +1 multiplies the group's odds by about
# 2.7. For one row, a base value plus the pushes adds up to that score. The check below
# confirms it for every group.
#
# For each group, the chart averages each feature's push toward that group, over the new
# rows that belong to it. Red bars push toward the group, blue bars push away. A long
# red bar marks the group out. All of it uses the new rows only, never the rows the
# model learned from. With k-means groups, the bars describe how k-means cut the data,
# not groups that exist in the world.
#
# The `new_rows` column counts the rows behind each group's bars. Bars from under about
# 30 rows are rough: small changes in the data can reorder them.

# %%
explain_now = CONFIG["EXPLAIN"] and not CONFIG["TEXT_COLUMN"]
if CONFIG["EXPLAIN"] and CONFIG["TEXT_COLUMN"]:
    print("SHAP per group needs number FEATURES. It is skipped for TEXT_COLUMN.")
if explain_now:
    import matplotlib.pyplot as plt
    import numpy as np
    from IPython.display import display

    from dskit import explain
    from dskit._progress import plain_progress_bars

    # SHAP imports tqdm.auto, which warns in Jupyter without widgets.
    plain_progress_bars()

    # A few hundred new rows are enough and keep the run short.
    explain_rows = x_new.reset_index(drop=True).head(settings.pick(100, 500))
    row_groups = np.asarray(y_new)[: len(explain_rows)]
    shap_results = [
        explain.shap_values_for(booster, explain_rows, background=x_train, class_index=label)
        for label in range(len(groups))
    ]
    unit = shap_results[0].output
    largest_gap = max(explain.additivity_gap(result) for result in shap_results)
    print(f"additivity check, largest gap over all groups: {largest_gap:.1e} ({unit})")

    pushes = pd.DataFrame(
        {
            group: explain.shap_by_group(shap_results[label], row_groups).get(label, np.nan)
            for label, group in enumerate(groups)
        }
    ).T

    fig, axes = plt.subplots(1, len(groups), figsize=(4 * len(groups), 3), sharex=True)
    for ax, (group, push) in zip(np.atleast_1d(axes), pushes.iterrows(), strict=True):
        ax.barh(push.index, push.to_numpy(), color=np.where(push > 0, "tab:red", "tab:blue"))
        ax.axvline(0, color="black", linewidth=0.8)
        ax.set_title(group, fontweight="bold")
        ax.invert_yaxis()
    fig.suptitle(f"Mean push toward own group ({unit}, new rows)", fontweight="bold")
    plt.tight_layout()
    plt.show()

    group_sizes = pd.Series(row_groups).value_counts()
    pushes["new_rows"] = [int(group_sizes.get(label, 0)) for label in range(len(groups))]
    display(pushes.round(2))

# %% [markdown]
# ### SHAP next to permutation importance
#
# Permutation importance shuffles one feature in the new rows and measures the drop in
# accuracy. Where it ranks features differently from SHAP, trust neither alone. Each
# shuffle is random, so the spread column shows how much the drop moves between repeats.
# A drop under twice its spread is marked `within_noise`: do not rank that feature. With
# only a few dozen new rows, treat close ranks as ties. This explains the model, not the
# world. A push is not a cause, and features that move together share credit in ways
# that can mislead.

# %%
if explain_now:
    from sklearn.inspection import permutation_importance

    shuffled = permutation_importance(booster, explain_rows, row_groups, scoring="accuracy",
                                      n_repeats=settings.pick(2, 10),
                                      random_state=settings.SEED)  # fmt: skip

    # The mean size of each feature's push, averaged over every group.
    push_sizes = [np.abs(result.values).mean(axis=0) for result in shap_results]
    ranking = pd.DataFrame(
        {"SHAP: mean |push|": np.mean(push_sizes, axis=0),
         "permutation: accuracy drop": shuffled.importances_mean,
         "permutation: spread": shuffled.importances_std},
        index=feature_names,
    ).sort_values("SHAP: mean |push|", ascending=False)  # fmt: skip
    ranking["within_noise"] = (
        ranking["permutation: accuracy drop"] < 2 * ranking["permutation: spread"]
    )
    print(f"permutation uses {len(explain_rows)} new rows")
    ranking["rank by SHAP"] = range(1, len(ranking) + 1)
    ranking["rank by permutation"] = (
        ranking["permutation: accuracy drop"].rank(ascending=False, method="min").astype(int)
    )
    display(ranking.round(3))
