# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How far does a bag of words get on movie-review sentiment?
#
# To sort reviews into positive and negative, you may not need a large neural network.
# Counting words may get you there. The choice decides how much compute, time, and
# explaining your sorter costs.
#
# A bag-of-words model ignores word order. It keeps only which words a review uses.
# Even so, it is a strong starting point for telling positive reviews from negative
# ones. You can also trace every prediction back to the words behind
# it.
#
# This notebook builds the classic models twice. First by hand: Naive Bayes and a
# perceptron, both working on word counts. Naive Bayes scores each word by how often it
# shows up in each class. A perceptron learns one weight per word by fixing its
# mistakes. Then with libraries: NLTK, scikit-learn, and a TF-IDF logistic regression
# (explained below). Finally it asks what a pretrained transformer adds. A transformer
# is a large neural network that reads the words in order. Pretrained means someone else
# already trained it on lots of text.
#
# **Data:** the Large Movie Review Dataset (Maas et al., 2011, released for research).
# It has 50,000 IMDB reviews, half positive and half negative. They come already split
# into 25,000 for training and 25,000 for testing.
#
# This notebook sets 5,000 of the training reviews aside as a validation set: rows kept
# aside to compare models ([glossary](../../../docs/glossary.md#splitting-and-validation)).
# The models are compared there. Only the chosen one meets the test set, once.
#
# **Transformer:** DistilBERT, already trained to judge the mood of single sentences
# (the SST-2 task, from the Stanford Sentiment Treebank; Apache 2.0). Here it only makes
# predictions. It is not trained further.

# %%
import functools
import json
import time
from collections import Counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from lime.lime_text import LimeTextExplainer
from nltk.classify import NaiveBayesClassifier
from scipy.sparse import csr_matrix
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

from dskit import explain, settings
from dskit.data import load_dataset
from dskit.eda.plots import confusion_heatmap
from dskit.finetune.data import test_subset
from dskit.nlp import classify
from dskit.nlp.text import clean_texts, ensure_nltk, tokenizer_name

pd.set_option("display.precision", 3)
pd.set_option("display.max_colwidth", 120)

# %% [markdown]
# ## Load the reviews

# %%
reviews = load_dataset("imdb_reviews")
if reviews["split"].nunique() < 2:
    # The small committed sample has test reviews only, so split it in half.
    train_idx, _ = train_test_split(
        reviews.index, test_size=0.5, stratify=reviews["label"], random_state=42
    )
    reviews["split"] = np.where(reviews.index.isin(train_idx), "train", "test")

train_all = reviews[reviews["split"] == "train"].reset_index(drop=True)
test = reviews[reviews["split"] == "test"].reset_index(drop=True)

# Set a validation set aside from the training reviews, with the same label mix.
# The models train on the rest and are compared on it, never on the test set.
n_valid = max(2, min(settings.pick(50, 5_000), len(train_all) // 5))
both_labels = train_all["label"].value_counts().min() >= 2
fit_rows, valid_rows = train_test_split(
    np.arange(len(train_all)), test_size=n_valid, random_state=settings.SEED,
    stratify=train_all["label"] if both_labels else None,
)  # fmt: skip
train = train_all.loc[fit_rows].reset_index(drop=True)
valid = train_all.loc[valid_rows].reset_index(drop=True)
print(f"train: {len(train):,}, validation: {len(valid):,}, test: {len(test):,} reviews")
pd.crosstab(reviews["split"], reviews["label"].map({0: "negative", 1: "positive"}))

# %% [markdown]
# ## Explore
#
# There are exactly as many positive as negative reviews. So accuracy, the share of
# reviews labeled correctly, is a fair score, and a coin flip would get 50%.
#
# Review length varies a lot. That matters later, because the transformer reads only
# the first 512 word pieces of each review. A word piece is a whole word or part of one.

# %%
train_all["words"] = train_all["text"].str.split().str.len()
print(train_all.groupby("label")["words"].describe()[["mean", "50%", "max"]])

fig, ax = plt.subplots(figsize=(8, 4))
for label, name in [(0, "negative"), (1, "positive")]:
    ax.hist(train_all.loc[train_all["label"] == label, "words"], bins=60, range=(0, 1200),
            alpha=0.6, label=name)  # fmt: skip
ax.set_xlabel("Words per review")
ax.set_ylabel("Reviews")
ax.set_title("Review length by sentiment", fontsize=14, fontweight="bold")
ax.legend()
plt.show()

# %%
print(train_all.loc[1, "text"][:300], "...")

# %% [markdown]
# ## Tokenize and clean
#
# Each review is split into tokens (single words) with NLTK's `word_tokenize` and
# lowercased. Punctuation and stop words are removed. Stop words are common words such
# as "the" and "of". The `<br />` line breaks left over from the web pages go too. The
# same steps live in `dskit.nlp.text.clean_text`.
#
# The stop-word list includes "not" and "no". So cleaning throws away some meaning on
# purpose, to keep the word list small.

# %%
ensure_nltk(download=not settings.FAST)  # never downloads in FAST mode
print("tokenizer:", tokenizer_name())

train_all_tokens = clean_texts(train_all["text"])
test_tokens = clean_texts(test["text"])
print(f"cleaned {len(train_all_tokens) + len(test_tokens):,} reviews")
print(train_all_tokens[0][:25])
train_tokens = [train_all_tokens[row] for row in fit_rows]
valid_tokens = [train_all_tokens[row] for row in valid_rows]

y_train_all = train_all["label"].to_numpy()
y_train = y_train_all[fit_rows]
y_valid = y_train_all[valid_rows]
y_test = test["label"].to_numpy()


def by_class(token_lists, labels):
    """Split tokenized reviews into the positive ones and the negative ones."""
    positive = [tokens for tokens, label in zip(token_lists, labels) if label == 1]
    negative = [tokens for tokens, label in zip(token_lists, labels) if label == 0]
    return positive, negative


train_positive, train_negative = by_class(train_tokens, y_train)
# All 25,000 training reviews, validation included: the chosen model is refit on them
all_positive, all_negative = by_class(train_all_tokens, y_train_all)

results = {}
predictions = {}
# For each model, a function that refits it on all training reviews and predicts the test
# set. Only the model chosen on validation ever calls its function.
refit_and_test = {}


def record(name, y_pred, seconds):
    """Store a model's validation predictions, accuracy, and training time."""
    predictions[name] = np.asarray(y_pred)
    results[name] = {
        "validation accuracy": accuracy_score(y_valid, y_pred),
        "train seconds": seconds,
    }


# %% [markdown]
# ## Library models
#
# NLTK's Naive Bayes takes, for each review, a dictionary of which words it contains.
# scikit-learn's perceptron gets the same dictionaries, turned into a table of numbers.


# %%
def labeled_word_sets(positive, negative):
    """NLTK's training input: one (word dictionary, sentiment) pair per review."""
    return classify.presence_features(negative, "neg") + classify.presence_features(positive, "pos")


def nltk_labels(model, word_sets):
    """NLTK's "pos" and "neg" guesses as 1 and 0."""
    return [1 if guess == "pos" else 0 for guess in model.classify_many(word_sets)]


valid_word_sets = classify.presence_features(valid_tokens)
test_word_sets = classify.presence_features(test_tokens)

start = time.perf_counter()
nltk_bayes = NaiveBayesClassifier.train(labeled_word_sets(train_positive, train_negative))
seconds = time.perf_counter() - start
record("NLTK Naive Bayes", nltk_labels(nltk_bayes, valid_word_sets), seconds)
refit_and_test["NLTK Naive Bayes"] = lambda: nltk_labels(
    NaiveBayesClassifier.train(labeled_word_sets(all_positive, all_negative)), test_word_sets
)
nltk_bayes.show_most_informative_features(10)


# %%
def int32_indices(X):
    """Convert DictVectorizer's 64-bit indices to the 32-bit ones the perceptron needs."""
    return csr_matrix((X.data, X.indices.astype(np.int32), X.indptr.astype(np.int32)), X.shape)


def fit_sk_perceptron(positive, negative):
    """Turn the word dictionaries into a table and fit scikit-learn's perceptron on it."""
    pairs = labeled_word_sets(positive, negative)
    vectorizer = DictVectorizer(sparse=True)
    matrix = int32_indices(vectorizer.fit_transform([features for features, _ in pairs]))
    targets = [0 if sentiment == "neg" else 1 for _, sentiment in pairs]
    model = Perceptron(max_iter=1000, random_state=42).fit(matrix, targets)
    return vectorizer, model


def sk_perceptron_labels(vectorizer, model, word_sets):
    return model.predict(int32_indices(vectorizer.transform(word_sets)))


start = time.perf_counter()
vectorizer, sk_perceptron = fit_sk_perceptron(train_positive, train_negative)
seconds = time.perf_counter() - start
record("scikit-learn perceptron", sk_perceptron_labels(vectorizer, sk_perceptron, valid_word_sets),
       seconds)  # fmt: skip
refit_and_test["scikit-learn perceptron"] = lambda: sk_perceptron_labels(
    *fit_sk_perceptron(all_positive, all_negative), test_word_sets
)
print(f"{len(vectorizer.feature_names_):,} distinct words")

# %% [markdown]
# ## The same models from scratch
#
# Both hand-written models work the same way. Each word has a weight for each class.
# A review's score for a class is the sum of `weight x count` over its words. The class
# with the larger score wins.
#
# **Naive Bayes.** The weights are the log of how often each word appears in each class.
# Take a word seen in only one class. Its probability in the other class is zero, and
# the log of zero is minus infinity. That one word then decides the whole review. Adding
# one to every count (Laplace smoothing) fixes this.

# %%
start = time.perf_counter()
bayes_weights = classify.naive_bayes(train_positive, train_negative, alpha=1.0)
record("Naive Bayes (scratch, Laplace)", classify.predict(valid_tokens, bayes_weights),
       time.perf_counter() - start)  # fmt: skip

bayes_unsmoothed = classify.naive_bayes(train_positive, train_negative, alpha=0)
record("Naive Bayes (scratch, no smoothing)", classify.predict(valid_tokens, bayes_unsmoothed), 0.0)
for alpha, name in [(1.0, "Naive Bayes (scratch, Laplace)"),
                    (0, "Naive Bayes (scratch, no smoothing)")]:  # fmt: skip
    refit_and_test[name] = lambda alpha=alpha: classify.predict(
        test_tokens, classify.naive_bayes(all_positive, all_negative, alpha=alpha)
    )
smoothed = results["Naive Bayes (scratch, Laplace)"]["validation accuracy"]
unsmoothed = results["Naive Bayes (scratch, no smoothing)"]["validation accuracy"]
print(f"validation accuracy with smoothing: {smoothed:.3f}, without: {unsmoothed:.3f}")

# A word with weight minus infinity in one class was never seen in that class
one_sided = sum(1 for class_weights in bayes_unsmoothed.values() if -np.inf in class_weights)
print(f"words seen in only one class: {one_sided:,} of {len(bayes_unsmoothed):,}")
train_accuracy = classify.accuracy(train_positive, train_negative, bayes_weights)
print(f"training accuracy with smoothing: {train_accuracy:.3f}")

# %% [markdown]
# **Perceptron.** Each time the model gets a training review wrong, it shifts that
# review's word weights toward the right class. An epoch is one pass through all the
# training reviews. The order is shuffled every epoch. Training stops once 90% of the
# training reviews are right, or after a fixed number of epochs.

# %%
start = time.perf_counter()
perceptron_weights, history = classify.perceptron(
    train_positive, train_negative, target_accuracy=0.90, max_epochs=settings.pick(3, 10),
    return_history=True,
)  # fmt: skip
record(
    "Perceptron (scratch)",
    classify.predict(valid_tokens, perceptron_weights),
    time.perf_counter() - start,
)
refit_and_test["Perceptron (scratch)"] = lambda: classify.predict(
    test_tokens,
    classify.perceptron(
        all_positive, all_negative, target_accuracy=0.90, max_epochs=settings.pick(3, 10)
    ),
)
print("training accuracy by epoch:", [round(accuracy, 3) for accuracy in history])

# %% [markdown]
# ## TF-IDF and logistic regression
#
# This is a stronger classic model. It counts single words and word pairs, so "not good"
# becomes a feature of its own. TF-IDF (term frequency, inverse document frequency)
# weighting then gives less weight to words that appear in almost every review.
#
# A logistic regression makes the call. It adds up one weight per word or pair and turns
# the sum into a probability. It uses L2 regularization: a penalty on large weights.
# That guards against overfitting, where a model memorizes its training reviews and
# then does worse on new ones. This model splits the raw text itself and keeps the stop
# words.


# %%
def fit_tfidf(texts, labels):
    """TF-IDF over single words and word pairs, then a logistic regression."""
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
        # C=4.0 is a weaker penalty than the default of 1.0. On your own data, choose C by
        # cross-validation on the training reviews.
        LogisticRegression(C=4.0, max_iter=1000),
    )
    return model.fit(texts, labels)


@functools.cache
def tfidf_on_all_training():
    """The same model refit on all 25,000 training reviews (fit once, then reused)."""
    return fit_tfidf(train_all["text"], y_train_all)


start = time.perf_counter()
tfidf_model = fit_tfidf(train["text"], y_train)
record(
    "TF-IDF + logistic regression", tfidf_model.predict(valid["text"]), time.perf_counter() - start
)
refit_and_test["TF-IDF + logistic regression"] = lambda: tfidf_on_all_training().predict(
    test["text"]
)

# %% [markdown]
# ## A pretrained transformer
#
# The transformer reads word pieces in order. So it can see negation, contrast ("the
# first half drags, but..."), and phrasing that a bag of words misses.
#
# It was trained on single sentences from movie reviews, not on this dataset. So this
# comparison uses no further training on these reviews. The model's earlier exposure
# to individual texts is unknown. It joins the comparison on
# validation. To save time, it runs on 1,000 validation reviews, half positive and half
# negative. Long reviews are cut at the model's limit of 512 word pieces. FAST mode skips
# this step because it needs the model download.

# %%
per_class = min(500, int(valid["label"].value_counts().min()))
subset = valid.groupby("label").sample(n=per_class, random_state=settings.SEED).index
transformer_pred = None
if settings.FAST:
    print("FAST mode: skipping the transformer (needs a ~270 MB model download).")
else:
    from dskit.nlp import transformer

    sentiment_pipeline = transformer.load_sentiment_pipeline()
    if sentiment_pipeline is None:
        print("Transformer model unavailable: skipping this step.")
    else:
        scored = transformer.predict_sentiment(
            valid.loc[subset, "text"].tolist(), sentiment_pipeline, batch_size=16
        )
        transformer_pred = scored["label"]
        print(f"DistilBERT scored {len(subset):,} validation reviews")

# %% [markdown]
# ## Results on validation
#
# Every classic model is scored on the full validation set. It is also scored on the
# 1,000 validation reviews the transformer saw, so the last column compares like with
# like. No model has been scored on the test set yet.

# %%
table = pd.DataFrame(results).T
table["accuracy on validation subset"] = [
    accuracy_score(y_valid[subset], predictions[name][subset]) for name in table.index
]
if transformer_pred is not None:
    table.loc["DistilBERT (SST-2), zero-shot", "accuracy on validation subset"] = accuracy_score(
        y_valid[subset], transformer_pred
    )
table.sort_values("accuracy on validation subset", ascending=False)

# %% [markdown]
# ## Choose on validation, then score the test set once
#
# The classic model with the best validation accuracy is the one you would ship. Only
# classic models are candidates: they train in seconds and run without a GPU, while the
# transformer is the comparison. The chosen model is refit on all 25,000 training
# reviews, validation included, and then scored on the test set. Only this one model
# is scored on test, so its score is not inflated by picking the best of several. A
# later cell also scores it on the 1,000 test reviews the fine-tuning example uses.

# %%
transformer_rows = [name for name in table.index if "DistilBERT" in name]
best_classical = table.drop(index=transformer_rows)["validation accuracy"].idxmax()
print(f"chosen on validation: {best_classical} "
      f"(validation accuracy {table.loc[best_classical, 'validation accuracy']:.3f})")  # fmt: skip
final_test_pred = np.asarray(refit_and_test[best_classical]())
final_test_accuracy = accuracy_score(y_test, final_test_pred)
print(f"test accuracy of {best_classical}, refit on all {len(train_all):,} training reviews: "
      f"{final_test_accuracy:.3f} on {len(test):,} test reviews")  # fmt: skip

# %% [markdown]
# **An outside reference: fine-tuning.** Fine-tuning means training a pretrained model a
# little further on your own data. The fine-tuning example
# (`examples/10-model-finetuning/sentiment-finetune`) fine-tunes DistilBERT on 4,000 IMDb
# training reviews. It scores it on 1,000 test reviews picked by
# `dskit.finetune.data.test_subset`. Its accuracy is read from that example's
# `metrics.json`, not retrained here.
#
# That number is a test score, so it does not belong in the validation table above. To
# set it beside something like for like, the cell below scores the chosen model on the
# same 1,000 test reviews. These are a subset of the test set already scored above, so no
# new model is being picked on test.

# %%
finetune_metrics = settings.ROOT / "examples/10-model-finetuning/sentiment-finetune/metrics.json"
if not settings.FAST and finetune_metrics.exists():
    finetuned = json.loads(finetune_metrics.read_text(encoding="utf-8"))
    finetuned_accuracy = finetuned["test_metrics"]["Fine-tuned DistilBERT (ours)"]["accuracy"]
    shared_test = test_subset(test).index
    print(f"on the fine-tuning example's {len(shared_test):,} test reviews:")
    print(f"  DistilBERT fine-tuned on {finetuned['train_rows']:,} IMDb reviews "
          f"(from its metrics.json): {finetuned_accuracy:.3f}")  # fmt: skip
    print(f"  {best_classical} (chosen here): "
          f"{accuracy_score(y_test[shared_test], final_test_pred[shared_test]):.3f}")  # fmt: skip
else:
    print("Fine-tuning reference skipped (FAST mode, or no metrics.json from that example).")

# %%
# Both panels use the same validation reviews, so they compare like with like
panels = [(best_classical, predictions[best_classical][subset])]
if transformer_pred is not None:
    panels.append(("DistilBERT (SST-2)", transformer_pred))
fig, axes = plt.subplots(1, len(panels), figsize=(4.8 * len(panels), 4), squeeze=False)
for ax, (name, predicted) in zip(axes[0], panels):
    confusion_heatmap(confusion_matrix(y_valid[subset], predicted), labels=["neg", "pos"],
                      title=f"{name}\n({len(subset):,} validation reviews)", ax=ax)  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## What the bag of words learned
#
# A word's polarity says how strongly it points to "positive" or "negative". It is the
# word's positive weight minus its negative weight in the smoothed Naive Bayes model.
#
# Words seen fewer than 300 times are left out. The rare words with extreme polarity are
# mostly names of actors, directors, and characters. They happen to appear in only a few
# good or bad films.

# %%
word_counts = sum(classify.word_class_counts(train_positive, train_negative), start=Counter())
classify.top_words(bayes_weights, n=12, counts=word_counts, min_count=settings.pick(3, 300))

# %% [markdown]
# ## Error analysis
#
# This section shows where the models disagree. Below are reviews from the 1,000
# validation reviews the transformer saw, in three groups:
#
# * the chosen bag-of-words model is wrong and the transformer right;
# * the reverse;
# * both are wrong.
#
# Each review lists the words that pushed the Naive Bayes score hardest. Positive values
# pull toward "positive". The chosen model may not be Naive Bayes, so these words show
# why a review is hard to read, not exactly why the chosen model got it wrong.

# %%
LABEL = {0: "negative", 1: "positive"}


def show_examples(mask, title, n=2):
    """Print the first n subset reviews where mask is True, with their top Naive Bayes words."""
    print(f"=== {title}: {mask.sum()} reviews")
    for row in subset[mask][:n]:
        top = classify.contributions(valid_tokens[row], bayes_weights).head(6)
        drivers = ", ".join(
            f"{word} ({contribution:+.1f})"
            for word, contribution in zip(top["word"], top["contribution"])
        )
        print(f"\n[true: {LABEL[y_valid[row]]}] {valid.loc[row, 'text'][:400]}...")
        print(f"  Naive Bayes drivers: {drivers}")
    print()


chosen_wrong = predictions[best_classical][subset] != y_valid[subset]
if transformer_pred is not None:
    transformer_wrong = transformer_pred != y_valid[subset]
    show_examples(chosen_wrong & ~transformer_wrong, f"{best_classical} wrong, transformer right")
    show_examples(~chosen_wrong & transformer_wrong, f"{best_classical} right, transformer wrong")
    show_examples(chosen_wrong & transformer_wrong, "both wrong")
else:
    show_examples(chosen_wrong, f"{best_classical} wrong")

# %% [markdown]
# ## Explain single predictions with LIME
#
# LIME is a tool that asks which words one prediction rests on. It deletes words at
# random from one review and watches the TF-IDF model's probability of "positive" move.
# A straight line fitted to those made-up reviews gives each word a weight. A positive
# weight pushes toward "positive".
#
# The model explained is TF-IDF refit on all 25,000 training reviews. When TF-IDF is the
# chosen model, it is the same model the test set scored. LIME picks no model, so using
# test reviews here does not bias the test score.
#
# Four held-out test reviews under 120 words are explained. Three are the most confident
# right call each way and the most confident wrong call. The fourth is the review
# closest to P = 0.5, where the model is unsure.
#
# LIME is random, so each review runs with five seeds. The words below are ranked by
# their mean weight over the seeds, not by one run. Three checks go with them:
#
# * top-5 agreement: the share of top-5 words that each pair of seeds shares;
# * the weight range over seeds: a range that touches zero means the word is noise;
# * the local fit's R2 (R squared): how well LIME's straight line matches the model near
#   the review. 1 is a perfect match and 0 is no better than a flat line.
#
# Near P = 0 or 1 the probability curve is flat, so LIME's weights are tiny slopes and
# its line fits loosely. The R2 shows how loose.

# %%
tfidf_model = tfidf_on_all_training()  # reused, not refit, if TF-IDF was chosen above
test_proba = tfidf_model.predict_proba(test["text"])[:, 1]
test_pred = (test_proba >= 0.5).astype(int)
is_short = (test["text"].str.split().str.len() <= 120).to_numpy()
confidence = pd.Series(np.abs(test_proba - 0.5))
picks = {
    "confident positive": is_short & (test_pred == 1) & (y_test == 1),
    "confident negative": is_short & (test_pred == 0) & (y_test == 0),
    "confident but wrong": is_short & (test_pred != y_test),
}
explain_rows = {name: int(confidence.where(mask, -1).idxmax()) for name, mask in picks.items()}
explain_rows["borderline"] = int(confidence.where(is_short, np.inf).idxmin())
LIME_SAMPLES = settings.pick(300, 1000)
SEEDS = range(5)


def lime_review(row, seed):
    # Lowercased so LIME's words match the vectorizer's. The model lowercases anyway.
    return explain.lime_text(tfidf_model.predict_proba, test.loc[row, "text"].lower(),
                             num_features=8, num_samples=LIME_SAMPLES, seed=seed)  # fmt: skip


def lime_fit_r2(row, seed):
    """R2 of LIME's local line for the same run (lime_text does not return it)."""
    explainer = LimeTextExplainer(random_state=seed, bow=True)
    explanation = explainer.explain_instance(
        test.loc[row, "text"].lower(),
        lambda texts: tfidf_model.predict_proba(list(texts)),
        labels=(1,),
        num_features=8,
        num_samples=LIME_SAMPLES,
    )
    return explanation.score


lime_tables, lime_summary = {}, {}
for name, row in explain_rows.items():
    runs = {seed: lime_review(row, seed) for seed in SEEDS}
    agreement = explain.lime_stability(runs.get, SEEDS, top=5)["agreement"]
    lime_tables[name] = explain.lime_weight_spread(runs.get, SEEDS)
    lime_summary[name] = {
        "review": row,
        "true": LABEL[y_test[row]],
        "P(positive)": test_proba[row],
        "mean top-5 agreement": agreement.mean(),
        "worst pair of seeds": agreement.min(),
        "local fit R2": np.mean([lime_fit_r2(row, seed) for seed in SEEDS]),
    }
    print(f"{name}: {test.loc[row, 'text'][:300]}...")
pd.DataFrame(lime_summary).T

# %% [markdown]
# The weight table shows each review's top 8 words by mean weight over the five seeds.
# `low` and `high` are the lowest and highest weight a word got. `same_sign` is the
# share of seeds whose weight has the mean's sign. A word missing from one run's top 8
# counts as weight 0 there.

# %%
pd.concat(
    {name: lime_table.head(8).set_index("word") for name, lime_table in lime_tables.items()}
).round(3)

# %% [markdown]
# ### LIME against the model's own coefficients
#
# This model is linear, so it has its own exact split of each score. The log-odds is the
# model's raw score before it becomes a probability: above 0 leans positive. Each word
# or word pair adds its TF-IDF value times its coefficient (its learned weight) to the
# log-odds. Those parts plus the intercept, a fixed starting value, add up to the
# model's output. The first line checks that.
#
# Deleting a word also deletes the word pairs it is in. So each word's total below is
# its own part plus the parts of its word pairs. LIME works in probability and the
# coefficients in log-odds. So compare which words come top, not the sizes.

# %%
vectorizer_step = tfidf_model.named_steps["tfidfvectorizer"]
logreg_step = tfidf_model.named_steps["logisticregression"]
terms = vectorizer_step.get_feature_names_out()


def coefficient_parts(text):
    """Each word and word pair in ``text``: TF-IDF value times coefficient (log-odds)."""
    row = vectorizer_step.transform([text]).tocoo()
    return pd.DataFrame({"term": terms[row.col], "part": row.data * logreg_step.coef_[0][row.col]})


def coefficient_words(text):
    """Per word: its own part plus the parts of the word pairs that contain it."""
    parts = coefficient_parts(text)
    per_word = parts.assign(word=parts["term"].str.split()).explode("word")
    table = per_word.groupby("word", as_index=False)["part"].sum()
    return table.reindex(table["part"].abs().sort_values(ascending=False).index)


gaps = []
for row in explain_rows.values():
    rebuilt = logreg_step.intercept_[0] + coefficient_parts(test.loc[row, "text"])["part"].sum()
    log_odds = tfidf_model.decision_function(test.loc[[row], "text"])[0]
    gaps.append(abs(rebuilt - log_odds))
additivity = max(gaps)
print(f"largest gap between intercept + parts and the model's log-odds: {additivity:.1e}")

lime_vs_coefficients = {}
for name, row in explain_rows.items():
    coef_table = coefficient_words(test.loc[row, "text"])
    lime_vs_coefficients[name] = {
        "LIME top 5 (mean of seeds)": ", ".join(lime_tables[name]["word"].head(5)),
        "coefficient top 5": ", ".join(coef_table["word"].head(5)),
        "shared": explain.top_inputs_agree(lime_tables[name], coef_table, top=5, column="word"),
    }
pd.DataFrame(lime_vs_coefficients).T

# %%
fig, axes = plt.subplots(1, len(lime_tables), figsize=(4.2 * len(lime_tables), 3.8))
for ax, (name, lime_table) in zip(np.atleast_1d(axes), lime_tables.items()):
    lime_table = lime_table.head(8).iloc[::-1]
    colors = np.where(lime_table["mean"] > 0, "#4C72B0", "#C44E52")
    spread = [lime_table["mean"] - lime_table["low"], lime_table["high"] - lime_table["mean"]]
    ax.barh(lime_table["word"], lime_table["mean"], color=colors, xerr=spread, capsize=2)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_title(name, fontsize=11)
    ax.set_xlabel("LIME weight (toward positive)")
fig.suptitle("Words that pushed each prediction (LIME, mean and range over 5 seeds)",
             fontweight="bold")  # fmt: skip
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **A bag of words gets most of the way.** On the 5,000 validation reviews, TF-IDF
#   with word pairs and logistic regression scores
#   **90.6%**, the best of the classic models, so it is
#   the one chosen. Refit on all 25,000 training reviews and scored once on the 25,000
#   test reviews, it gets **90.4%** right, against 50% for a coin flip. So it sorts about
#   9 reviews in 10 correctly. Some validation and test reviews exactly repeat training
#   text. See the README for the overlap counts. This does not measure accuracy on
#   entirely new text.
# * **The simpler bag-of-words models do a little worse on validation.** The scores are
#   87.6% for scikit-learn's perceptron,
#   86.5% for NLTK's Naive Bayes,
#   84.8% for the hand-written perceptron, and
#   85.7% for the
#   hand-written Naive Bayes. For a review sorter, start with TF-IDF.
# * **The zero-shot transformer only ties the best classic model here.** On the same
#   1,000 validation reviews, DistilBERT scores
#   **89.3%** against
#   89.1% for TF-IDF. Two more correct predictions leave the ranking uncertain.
#   DistilBERT reads only the start of long reviews and takes longer per review here.
# * **Fine-tuning reaches about the same level as TF-IDF.** This is an outside reference,
#   not part of the validation comparison. The fine-tuning example trains DistilBERT on
#   4,000 IMDb reviews and scores **91.2%** on its own 1,000 test reviews. On those same
#   test reviews the chosen TF-IDF model scores 90.8%. That example tests the gaps: it
#   beats TF-IDF trained on the same 4,000 reviews and ties TF-IDF trained on all
#   25,000. It removes the `<br />` tags first, so its TF-IDF and zero-shot scores are
#   slightly higher than the ones here.
# * **The two make different mistakes.** On the 1,000 validation reviews, TF-IDF is
#   wrong and the transformer right on
#   58. The reverse happens on
#   56, and both are wrong on only
#   51. So combining them might help, but that is not tested here.
# * **In these examples the transformer reads a hedge, but ironic praise fools it.** It gets
#   the negative review that calls a Western "essentially routine (though featuring a nice enough score)"
#   right where TF-IDF fails. It gets
#   the negative review that calls "Deathstalker" "so bad that you are going to have the time of your life"
#   wrong where TF-IDF is right.
# * **Smoothing matters for Naive Bayes.**
#   55,765 of the
#   89,639 training words occur in only one class.
#   Without Laplace smoothing each of them rules out the other class, and validation
#   accuracy falls from 85.7% to
#   68.3%.
# * **The learned word polarities make sense.** "beautifully", "superb", and "touching"
#   sit on one side. "waste", "pointless", and "laughable" sit on the other. Explicit ratings such as "2/10" and "7/10" are among
#   NLTK's most telling features.
# * **LIME mostly agrees with the TF-IDF model's own coefficients.** On four short
#   held-out reviews, LIME's top 5 words (ranked by mean weight over five seeds) share 3
#   or 4 words with the coefficient split (shared 0.6 to 0.8). So both point to mostly
#   the same words.
# * **The coefficient split is exact.** The coefficient parts plus the intercept match
#   the model's log-odds with a gap of 1.8e-16. That gap is rounding error.
# * **Only the top few LIME words are steady across seeds.** On the three confident
#   reviews, top-5 agreement is 0.84 to 0.88 on average, never below 0.8. So two runs
#   share about 4 of their top 5 words. On the borderline review (P = 0.501), agreement
#   drops to 0.7, worst pair 0.6.
# * **Lower down the list, LIME weights drift and are noise.** On the confident positive
#   review, "best" ranges from 0.000 to 0.023. "superb" ranges from 0.000 to 0.017 and
#   keeps its sign in only 0.6 of runs. Treat such words as noise.
# * **LIME's straight line fits loosely on confident reviews.** The local fit R2 is
#   0.198 to 0.655 on the confident reviews and 0.617 on the borderline one. At the low
#   end the line misses most of how the model's output moves. Near P = 0 or 1 the
#   probability barely moves, so the weights are tiny slopes.
# * **The confident but wrong review leans on praise words.** It is labeled negative,
#   yet the model gives it 0.990 for positive, and LIME's top 5 are "great", "best",
#   "is", "well", and "definitely". Both LIME and the coefficients rank the stop word
#   "is" high (LIME 0.032 to 0.037), because deleting it also removes word pairs such as
#   "is definitely".
# * **The model gives weight to markup too.** On the borderline review, "wonderful"
#   pushes up most (0.139). "br", left over from the `<br />` line breaks, pushes down
#   (-0.073).
# * **LIME and the coefficients explain the model, not the world.** A heavy word goes
#   with the rating but is not a cause of it. Words that appear together share credit in
#   ways that can mislead.
#
# ## Reuse
#
# * Template: `templates/08-nlp/text_classification.py`
# * Functions: `dskit.nlp.text.clean_text` (with a tokenizer that works offline),
#   `dskit.nlp.classify.naive_bayes`, `perceptron`, `predict`, `top_words`, and
#   `contributions` (the last two also power the app's Sentiment page),
#   `dskit.explain.lime_text`, `lime_stability`, `lime_weight_spread`, and
#   `top_inputs_agree`, and the transformer helpers in `dskit.nlp`
#   (`load_sentiment_pipeline`, `predict_sentiment`).
