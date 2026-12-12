# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Text classification template
#
# Which label does each text belong to, such as spam or not, or positive or negative?
# Sorting thousands of texts by hand is slow, and simple word-based models often do it
# well. Their score is also the one any fancier model has to beat. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA`, `TEXT`, and `LABEL` first.
# The demo labels movie reviews as positive or negative.
#
# The models here are bag-of-words models: they look at which words appear, not at
# their order.
#
# The steps:
# 1. Split the texts into a
#    [training set](../../docs/glossary.md#splitting-and-validation) to learn from and a
#    [test set](../../docs/glossary.md#splitting-and-validation) to score on. Or use a
#    split column you already have.
# 2. Look at how common each label is and how long the texts are.
# 3. Compare the models on macro
#    [F1](../../docs/glossary.md#scores-for-predicting-categories) with
#    [cross-validation](../../docs/glossary.md#splitting-and-validation) on the training
#    texts. Cross-validation fits on part of them, scores on the rest, and repeats on
#    several slices. F1 balances two things for one label: how many of its texts the
#    model finds, and how many of its guesses are right. Macro F1 averages F1 over the
#    labels, so a rare label counts as much as a common one. The models lower-case and
#    split the text themselves, using the training texts only.
# 4. Score only the best model on the test set, beside the baseline, with
#    [accuracy](../../docs/glossary.md#scores-for-predicting-categories) (the share of
#    texts labeled right) and macro F1. Show where it goes wrong with a
#    [confusion matrix](../../docs/glossary.md#scores-for-predicting-categories): a
#    table of true labels against predicted ones.
# 5. Show the words with the largest weights in the best linear model, for each label.
# 6. Optional: explain single predictions with [LIME](../../docs/glossary.md#fitting),
#    which tests how the prediction moves when words are removed. Set `EXPLAIN` to False
#    to skip it.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/08-nlp/movie-review-sentiment/`.
#
# The saved demo keeps the earlier run's model outputs. The updated input checks
# do not establish that your data or split fits the question.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "imdb_reviews",
    # The column with the text.
    "TEXT": "text",
    # The column with the label to predict.
    "LABEL": "label",
    # A column that marks each row "train" or "test", if your data has one. Capital
    # letters and spaces around the word do not matter. Set to None to split at random,
    # keeping the same share of each label on both sides.
    "SPLIT_COLUMN": "split",
    # The share of rows kept aside for the test when splitting at random (0.25 = 25%).
    # Keep it unless you have very few rows.
    "TEST_SIZE": 0.25,
    # The models to compare. Keep "majority" as the baseline: it always guesses the most
    # common label.
    # - count_nb: Naive Bayes on word counts. It adds up how typical each word is of
    #   each label.
    # - tfidf_logreg and tfidf_svm: logistic regression or a linear SVM (support vector
    #   machine) on TF-IDF. TF-IDF scores words by how special they are to a text.
    #   Both models learn one weight per word.
    "MODELS": ["majority", "count_nb", "tfidf_logreg", "tfidf_svm"],
    # Big tables are cut to a random sample of this many rows, so the run stays short.
    # Set to None to use every row, or lower it if the run is slow.
    "MAX_ROWS": 20_000,
    # Add the optional "Explain the model" section at the end (LIME on a few test
    # texts).
    "EXPLAIN": True,
    # LIME explains texts of at most this many words, because its cost and its noise
    # grow with text length.
    "LIME_MAX_WORDS": 150,
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC

from dskit import settings
from dskit.data import load_table
from dskit.data.validation import check_columns, marked_split
from dskit.eda.plots import confusion_heatmap

df = load_table(CONFIG["DATA"])
check_columns(df, [CONFIG["TEXT"]], CONFIG["LABEL"])
if df[[CONFIG["TEXT"], CONFIG["LABEL"]]].isna().any().any():
    raise ValueError("Some text or labels are missing. Check why before choosing any exclusions.")
if "majority" not in CONFIG["MODELS"]:
    raise ValueError("Keep majority in MODELS as the baseline.")
split_column = CONFIG["SPLIT_COLUMN"]
if df.attrs.get("shared_sample") and CONFIG["DATA"] == "imdb_reviews" and split_column == "split":
    # The bundled practice file contains only rows marked test.
    print("The shared sample uses a random split for practice. These numbers are not results.")
    split_column = None
if split_column is not None:
    if split_column in (CONFIG["TEXT"], CONFIG["LABEL"]):
        raise ValueError("Use separate columns for the split, input text, and label.")
    marked_split(df, split_column)  # Check all assignments before any row limit.
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)

if split_column is not None:
    train_rows, test_rows = marked_split(df, split_column)
else:
    train_rows, test_rows = train_test_split(df, test_size=CONFIG["TEST_SIZE"],
                                             stratify=df[CONFIG["LABEL"]],
                                             random_state=settings.SEED)  # fmt: skip

X_train = train_rows[CONFIG["TEXT"]].astype(str)
X_test = test_rows[CONFIG["TEXT"]].astype(str)
y_train = train_rows[CONFIG["LABEL"]].to_numpy()
y_test = test_rows[CONFIG["LABEL"]].to_numpy()
counts = pd.Series(y_train).value_counts()
if len(counts) < 2 or counts.min() < settings.CV_FOLDS:
    raise ValueError(
        f"Cross-validation needs at least two labels and {settings.CV_FOLDS} training "
        "texts per label. Check the split and MAX_ROWS before fitting."
    )
print(f"{len(df):,} texts; train {len(train_rows):,}, test {len(test_rows):,}")

# %% [markdown]
# ## Labels and text lengths

# %%
print(counts.rename("training texts"))

lengths = X_train.str.split().str.len()
lengths.hist(bins=50)
plt.xlabel("Words per text")
plt.ylabel("Texts")
plt.title("Text length (training set)")
plt.show()

# %% [markdown]
# ## Compare models

# %%
SKLEARN = {
    "majority": lambda: DummyClassifier(strategy="most_frequent"),
    "count_nb": lambda: make_pipeline(CountVectorizer(min_df=2), MultinomialNB()),
    "tfidf_logreg": lambda: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LogisticRegression(max_iter=1000),
    ),
    "tfidf_svm": lambda: make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        LinearSVC(random_state=settings.SEED),
    ),
}

cv_scores, fitted = {}, {}
for model_name in CONFIG["MODELS"]:
    fold_scores = cross_val_score(
        SKLEARN[model_name](),
        X_train,
        y_train,
        cv=settings.CV_FOLDS,
        scoring="f1_macro",
        error_score="raise",
    )
    # The spread shows how sensitive the score is to the rows in each fold.
    cv_scores[model_name] = {"CV macro F1": fold_scores.mean(), "std": fold_scores.std()}
    fitted[model_name] = SKLEARN[model_name]().fit(X_train, y_train)

comparison = pd.DataFrame(cv_scores).T.sort_values("CV macro F1", ascending=False)
comparison

# %% [markdown]
# ## Best model
#
# The best model is picked on the training texts alone. The test set scores only that
# model, once, so its score is a fair guess for new texts. The baseline, which always
# guesses the most common training label, is scored on the same test texts. The gap
# between the two rows is what the model adds.

# %%
best_name = comparison.index[0]
predicted = fitted[best_name].predict(X_test)
baseline = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
labels = sorted(set(y_train) | set(y_test))
if set(y_train) != set(y_test):
    print(
        "Some labels are absent from training or testing. Both scores count missing labels as zero in macro F1."
    )
    print(pd.Series(y_test).value_counts().reindex(labels, fill_value=0).rename("test texts"))
test_scores = pd.DataFrame(
    {
        name: {"accuracy": accuracy_score(y_test, guesses),
               "macro F1": f1_score(y_test, guesses, labels=labels, average="macro", zero_division=0)}
        for name, guesses in [("baseline (most common label)", baseline.predict(X_test)),
                              (f"{best_name} (best model)", predicted)]
    }
).T  # fmt: skip
print("Scores on the test set:")
print(test_scores.round(3))

confusion_heatmap(confusion_matrix(y_test, predicted, labels=labels), labels=labels,
                  title=f"Confusion matrix: {best_name}")  # fmt: skip
plt.show()

# %%
# The words with the largest weights for each label, in the best linear model.
top_words = None
linear_models = [name for name in comparison.index if name.startswith("tfidf")]
if linear_models:
    pipeline = fitted[linear_models[0]]
    vocabulary = pipeline[0].get_feature_names_out()
    classifier = pipeline[-1]

    # With two labels there is one row of weights: above 0 leans to the second label
    if len(classifier.classes_) > 2:
        weights = classifier.coef_
    else:
        weights = [-classifier.coef_[0], classifier.coef_[0]]

    top_by_label = {}
    for label, label_weights in zip(classifier.classes_, weights):
        largest_first = np.argsort(label_weights)[::-1]
        top_by_label[str(label)] = vocabulary[largest_first[:10]]
    top_words = pd.DataFrame(top_by_label)
    print(f"Top words per label: {linear_models[0]}")
top_words

# %% [markdown]
# ## Explain the model (optional)
#
# This section answers "which words did this prediction rest on?". Set `EXPLAIN` to
# `False` in `CONFIG` to skip it.
#
# **LIME** deletes words at random from one text and watches the model's probability
# move. A straight line fitted to those made-up texts gives each word a weight. A
# positive weight pushes toward the predicted label. LIME needs probabilities, so it
# explains the best model in the comparison that gives them (not the SVM). It explains
# three test texts the model never trained on. They are the most confident right call,
# the least confident call, and the most confident wrong one.
#
# LIME's cost and noise grow with text length. So it picks texts of at most
# `LIME_MAX_WORDS` words, a setting in `CONFIG`. If there are none, it uses all texts.
#
# LIME is random, so each text runs with five
# [seeds](../../docs/glossary.md#data-and-set-up) (five different random starts). Words
# are ranked by their mean weight over the seeds. The summary has two checks:
#
# * stability: how many of the top-5 words two seeds share, from 0 to 1. The table
#   gives the mean over all pairs of seeds and the worst pair. Below about 0.7, do not
#   trust that explanation;
# * the weight range over seeds. A word missing from one run's top 8 counts as 0 there.
#   A word whose range touches zero is noise. The cell lists those words. Do not report
#   them. Raising `lime_samples` can make them steadier.

# %%
if CONFIG["EXPLAIN"]:
    from IPython.display import display

    from dskit.explain import lime_stability, lime_text, lime_weight_spread

    with_probabilities = [name for name in comparison.index
                          if name in fitted and name != "majority"
                          and hasattr(fitted[name], "predict_proba")]  # fmt: skip
    explained = with_probabilities[0] if with_probabilities else None
    if explained is None:
        print("No model with probabilities in MODELS. Add tfidf_logreg or count_nb.")
    else:
        model = fitted[explained]
        texts = X_test.reset_index(drop=True)
        probabilities = model.predict_proba(texts)
        predicted_labels = model.classes_[probabilities.argmax(axis=1)]
        confidence = pd.Series(probabilities.max(axis=1))
        wrong = predicted_labels != y_test
        is_short = (texts.str.split().str.len() <= CONFIG["LIME_MAX_WORDS"]).to_numpy()

        def pick_row(mask, most=True):
            """Most (or least) confident text in ``mask``, short texts first."""
            mask = mask & is_short if (mask & is_short).any() else mask
            if most:
                return int(confidence.where(mask, -1).idxmax())
            return int(confidence.where(mask, np.inf).idxmin())

        everything = np.ones(len(texts), dtype=bool)
        picks = {"most confident": pick_row(~wrong),
                 "least confident": pick_row(everything, most=False)}  # fmt: skip
        if wrong.any():
            picks["confident but wrong"] = pick_row(wrong)
        lime_samples = settings.pick(300, 1000)

        def lime_for(row, seed):
            # LIME explains the predicted label. Lowercase to match the vectorizer.
            return lime_text(model.predict_proba, texts[row].lower(), num_features=8,
                             class_index=int(probabilities[row].argmax()),
                             num_samples=lime_samples, seed=seed)  # fmt: skip

        lime_tables, summary = {}, []
        for case, row in picks.items():
            runs = {seed: lime_for(row, seed) for seed in range(5)}
            agreement = lime_stability(runs.get, runs, top=5)["agreement"]
            lime_tables[case] = lime_weight_spread(runs.get, runs)

            top_eight = lime_tables[case].head(8)
            range_touches_zero = (top_eight["low"] <= 0) & (top_eight["high"] >= 0)
            noisy_words = top_eight.loc[range_touches_zero, "word"]
            summary.append({"text": case, "true": y_test[row], "predicted": predicted_labels[row],
                            "probability": probabilities[row].max(),
                            "words": len(texts[row].split()),
                            "stability mean": agreement.mean(),
                            "stability worst pair": agreement.min(),
                            "stable": agreement.mean() >= 0.7})  # fmt: skip
            if CONFIG["DATA"] == "imdb_reviews":
                print(f"{case}: {texts[row][:200]}...")
            print(f"  words whose weight range touches zero: {', '.join(noisy_words) or 'none'}")
        print(f"Explained model: {explained}")
        display(pd.DataFrame(summary).set_index("text").round(3))

        fig, axes = plt.subplots(1, len(lime_tables), figsize=(4.6 * len(lime_tables), 3.8))
        for ax, (case, table) in zip(np.atleast_1d(axes), lime_tables.items()):
            table = table.head(8).iloc[::-1]
            spread = [table["mean"] - table["low"], table["high"] - table["mean"]]
            ax.barh(table["word"], table["mean"], xerr=spread, capsize=2,
                    color=np.where(table["mean"] > 0, "tab:red", "tab:blue"))  # fmt: skip
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(case, fontweight="bold")
            ax.set_xlabel("LIME weight (toward the predicted label)")
        fig.suptitle("LIME: mean weight and range over 5 seeds", fontweight="bold")
        plt.tight_layout()
        plt.show()

# %% [markdown]
# **Read this before you report it.** LIME explains the model, not the world. A word
# with a large weight is not a cause of the label. Words that appear together, such as
# a name and a title, share credit in ways that can mislead. Report the stability next
# to any LIME chart. To check LIME against a linear model's own weights, see
# `examples/08-nlp/movie-review-sentiment/`.
