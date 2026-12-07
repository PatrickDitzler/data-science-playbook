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
# 4. Score only the best model on the test set, with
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

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "imdb_reviews",
    # The column with the text.
    "TEXT": "text",
    # The column with the label to predict.
    "LABEL": "label",
    # A column that marks each row "train" or "test", if your data has one. Set to
    # None to split at random, keeping the same share of each label on both sides.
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
from dskit.eda.plots import confusion_heatmap

df = load_table(CONFIG["DATA"]).dropna(subset=[CONFIG["TEXT"], CONFIG["LABEL"]])
if CONFIG["MAX_ROWS"] and len(df) > CONFIG["MAX_ROWS"]:
    df = df.sample(n=CONFIG["MAX_ROWS"], random_state=settings.SEED)
split_col = CONFIG["SPLIT_COLUMN"]
if split_col and split_col in df and df[split_col].nunique() >= 2:
    train, test = df[df[split_col] == "train"], df[df[split_col] != "train"]
else:
    train, test = train_test_split(df, test_size=CONFIG["TEST_SIZE"],
                                   stratify=df[CONFIG["LABEL"]], random_state=settings.SEED)  # fmt: skip
X_train, X_test = train[CONFIG["TEXT"]].astype(str), test[CONFIG["TEXT"]].astype(str)
y_train, y_test = train[CONFIG["LABEL"]].to_numpy(), test[CONFIG["LABEL"]].to_numpy()
print(f"{len(df):,} texts; train {len(train):,}, test {len(test):,}")

# %% [markdown]
# ## Labels and text lengths

# %%
print(pd.Series(y_train).value_counts().rename("training texts"))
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
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True), LinearSVC()
    ),
}
results, fitted = {}, {}
for name in CONFIG["MODELS"]:
    results[name] = cross_val_score(SKLEARN[name](), X_train, y_train,
                                    cv=settings.CV_FOLDS, scoring="f1_macro").mean()  # fmt: skip
    fitted[name] = SKLEARN[name]().fit(X_train, y_train)
comparison = pd.Series(results, name="CV macro F1").sort_values(ascending=False).to_frame()
comparison

# %% [markdown]
# ## Best model
#
# The best model is picked on the training texts alone. The test set scores only that
# model, once, so its score is a fair guess for new texts.

# %%
best = comparison.index[0]
predicted = fitted[best].predict(X_test)
print(f"{best} on the test set: accuracy {accuracy_score(y_test, predicted):.3f}, "
      f"macro F1 {f1_score(y_test, predicted, average='macro'):.3f}")  # fmt: skip
labels = sorted(set(y_test))
confusion_heatmap(confusion_matrix(y_test, predicted, labels=labels), labels=labels,
                  title=f"Confusion matrix: {best}")  # fmt: skip
plt.show()

# %%
# The words with the largest weights for each label, in the best linear model.
top_words = None
linear = [m for m in comparison.index if m.startswith("tfidf")]  # the linear models
if linear:
    terms, clf = fitted[linear[0]][0].get_feature_names_out(), fitted[linear[0]][-1]
    # With two labels there is one row of weights: above 0 leans to the second label
    weights = clf.coef_ if len(clf.classes_) > 2 else [-clf.coef_[0], clf.coef_[0]]
    top_words = pd.DataFrame(
        {str(c): terms[np.argsort(w)[::-1][:10]] for c, w in zip(clf.classes_, weights)}
    )
    print(f"Top words per label: {linear[0]}")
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
# `LIME_MAX_WORDS` words. If there are none, it uses all texts.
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
LIME_MAX_WORDS = 150

if CONFIG["EXPLAIN"]:
    from IPython.display import display

    from dskit.explain import lime_stability, lime_text, lime_weight_spread

    usable = [m for m in comparison.index
              if m in fitted and m != "majority" and hasattr(fitted[m], "predict_proba")]  # fmt: skip
    explained = usable[0] if usable else None
    if explained is None:
        print("No model with probabilities in MODELS. Add tfidf_logreg or count_nb.")
    else:
        model = fitted[explained]
        texts = X_test.reset_index(drop=True)
        proba = model.predict_proba(texts)
        pred = model.classes_[proba.argmax(axis=1)]
        confidence = pd.Series(proba.max(axis=1))
        wrong = pred != y_test
        short = (texts.str.split().str.len() <= LIME_MAX_WORDS).to_numpy()

        def pick_row(mask, most=True):
            """Most (or least) confident text in ``mask``, short texts first."""
            mask = mask & short if (mask & short).any() else mask
            return int(confidence.where(mask, -1).idxmax() if most
                       else confidence.where(mask, np.inf).idxmin())  # fmt: skip

        everything = np.ones(len(texts), dtype=bool)
        picks = {"most confident": pick_row(~wrong),
                 "least confident": pick_row(everything, most=False)}  # fmt: skip
        if wrong.any():
            picks["confident but wrong"] = pick_row(wrong)
        lime_samples = settings.pick(300, 1000)

        def lime_for(i, seed):
            # LIME explains the predicted label. Lowercase to match the vectorizer.
            return lime_text(model.predict_proba, texts[i].lower(), num_features=8,
                             class_index=int(proba[i].argmax()), num_samples=lime_samples,
                             seed=seed)  # fmt: skip

        lime_tables, summary = {}, []
        for label, i in picks.items():
            runs = {seed: lime_for(i, seed) for seed in range(5)}
            agreement = lime_stability(runs.get, runs, top=5)["agreement"]
            lime_tables[label] = lime_weight_spread(runs.get, runs)
            top = lime_tables[label].head(8)
            noisy = top.loc[(top["low"] <= 0) & (top["high"] >= 0), "word"]
            summary.append({"text": label, "true": y_test[i], "predicted": pred[i],
                            "probability": proba[i].max(), "words": len(texts[i].split()),
                            "stability mean": agreement.mean(),
                            "stability worst pair": agreement.min(),
                            "stable": agreement.mean() >= 0.7})  # fmt: skip
            print(f"{label}: {texts[i][:200]}...")
            print(f"  words whose weight range touches zero: {', '.join(noisy) or 'none'}")
        print(f"Explained model: {explained}")
        display(pd.DataFrame(summary).set_index("text").round(3))

        fig, axes = plt.subplots(1, len(lime_tables), figsize=(4.6 * len(lime_tables), 3.8))
        for ax, (label, table) in zip(np.atleast_1d(axes), lime_tables.items()):
            table = table.head(8).iloc[::-1]
            spread = [table["mean"] - table["low"], table["high"] - table["mean"]]
            ax.barh(table["word"], table["mean"], xerr=spread, capsize=2,
                    color=np.where(table["mean"] > 0, "tab:red", "tab:blue"))  # fmt: skip
            ax.axvline(0, color="black", linewidth=0.8)
            ax.set_title(label, fontweight="bold")
            ax.set_xlabel("LIME weight (towards the predicted label)")
        fig.suptitle("LIME: mean weight and range over 5 seeds", fontweight="bold")
        plt.tight_layout()
        plt.show()

# %% [markdown]
# **Read this before you report it.** LIME explains the model, not the world. A word
# with a large weight is not a cause of the label. Words that appear together, such as
# a name and a title, share credit in ways that can mislead. Report the stability next
# to any LIME chart. To check LIME against a linear model's own weights, see
# `examples/08-nlp/movie-review-sentiment/`.
