# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Restoring missing words and predicting the next character with n-gram models
#
# Counting what usually comes next is the oldest kind of language model: a model that
# gives each possible next word or letter a probability. Knowing where counting breaks
# shows why newer models exist.
#
# Before neural networks, this was the standard way to guess the next word. In a large
# body of text, you count how often each word followed the previous one, two, or four
# words. A run of n words is called an n-gram: a bigram is two words, a fivegram five.
#
# This notebook tests how far counting alone gets on two tasks, using Shakespeare:
#
# * **restoring words** that were deleted from a passage, and
# * **predicting the next character** of a line from the four characters before it.
#
# Counting has one well-known weakness. Any sequence never seen in training gets a
# probability of zero. The second half adds a fix, add-k smoothing with backoff, and
# measures the effect with perplexity. Both terms are explained below.
#
# **Data:** *The Complete Works of William Shakespeare*, Project Gutenberg ebook 100
# (public domain in the USA). The Gutenberg header and license text are removed on load.
# The models learn from the training set. Settings are chosen on the validation set, and
# the test set gives the final, honest score. The sets are split **by work**. So no line
# of a test play was ever seen in training.
#

# %%
from collections import Counter
from itertools import pairwise

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import settings
from dskit.data import load_dataset
from dskit.nlp.ngram import (
    DELETED,
    UNK,
    AddKBackoffLM,
    delete_tokens,
    fill_gaps,
    restoration_accuracy,
)
from dskit.nlp.text import clean_text, ensure_nltk, stopwords_name, tokenizer_name

pd.set_option("display.float_format", "{:,.3f}".format)

# %% [markdown]
# ## Load and split by work
#
# The validation and test sets each take about one work in ten, from the plays only.
# The sonnets and long poems always stay in training. Project Gutenberg marks italics
# (stage directions such as _Exit._) with underscores. The code removes them.

# %%
works = load_dataset("shakespeare")
works["text"] = works["text"].str.replace("_", " ", regex=False)
POEMS = ["SONNETS", "LOVER", "PILGRIM", "PHOENIX", "LUCRECE", "VENUS AND ADONIS"]
is_play = ~works["work"].str.upper().str.contains("|".join(POEMS))

rng = np.random.default_rng(42)
plays = rng.permutation(np.flatnonzero(is_play))
n_held_out = max(1, round(0.1 * len(works)))
split = np.full(len(works), "train", dtype=object)
split[plays[:n_held_out]] = "test"
split[plays[n_held_out : 2 * n_held_out]] = "validation"
works["split"] = split
works["characters"] = works["text"].str.len()

works.groupby("split").agg(works=("work", "count"), characters=("characters", "sum"))

# %%
for name in ["validation", "test"]:
    print(f"{name}: {', '.join(works.loc[works['split'] == name, 'work'].str.title())}")

# %%
print(works.loc[works["split"] == "train", "text"].iloc[0][:500])

# %% [markdown]
# ## Words: clean, count, and predict
#
# The text is split into tokens and lowercased. A token is one unit the model counts:
# here a word. Punctuation and stop words (common words such as "the" and "of") are
# removed. So the models predict meaningful words such as "crown", "lord", and "love".
# Old forms such as "thou", "thee", and "hath" are not on the modern stop-word list, so
# they stay.

# %%
ensure_nltk(download=not settings.FAST)  # never downloads in FAST mode
# The word splitter and the stop-word list each fall back to a simpler one when the NLTK
# data is missing, and the numbers below depend on both.
print("tokenizer:", tokenizer_name(), "| stop-word list:", stopwords_name())

works["tokens"] = [clean_text(text) for text in works["text"]]
print("tokenized")

train_docs = works.loc[works["split"] == "train", "tokens"].tolist()
validation_docs = works.loc[works["split"] == "validation", "tokens"]
validation_words = [token for tokens in validation_docs for token in tokens]
test_docs = works.loc[works["split"] == "test", "tokens"]
test_words = [token for tokens in test_docs for token in tokens]
train_count = sum(map(len, train_docs))
train_vocabulary = {token for doc in train_docs for token in doc}
print(f"tokens: train {train_count:,}, validation {len(validation_words):,}, "
      f"test {len(test_words):,}; training vocabulary {len(train_vocabulary):,}")  # fmt: skip

# %%
# Plain counting models: the most common next word after the exact history.
plain_models = {
    n: AddKBackoffLM(n=n, k=0, min_count=1, backoff=False).fit(train_docs) for n in (2, 5)
}

pair_counts = Counter(pair for doc in train_docs for pair in pairwise(doc))
print("most common word pairs:", pair_counts.most_common(8))

five_counts = Counter(tuple(doc[i : i + 5]) for doc in train_docs for i in range(len(doc) - 4))
print(f"distinct runs of five words: {len(five_counts):,} of {five_counts.total():,}")

for history in [["good"], ["noble"], ["sweet"], ["thou"]]:
    print(history, "->", plain_models[2].predict_next(history, top_n=5))

# %% [markdown]
# Almost every fivegram appears only once. Even in Shakespeare, the same five meaningful
# words in a row rarely repeat. This is the sparsity problem: most long sequences are
# too rare to count. It shows up as soon as the models try to fill gaps.
#
# ## Restoring deleted words
#
# One word in ten is replaced by `<DELETED>`. This happens after cleaning, so the
# damaged and original texts stay lined up. Each model fills every gap from the words
# before it. These models read left to right, so they ignore the words after the gap,
# which could also help.
#
# The history is the run of words before the gap. The plain counting models answer
# `<UNK>` (unknown) when the history never appeared in training. The backoff model
# shortens the history until it finds one that did.
#
# Six restorers are compared on the validation plays. The one that restores the most
# words there is then scored on the test plays, once, beside the baseline: always
# guessing the most common word.


# %%
def restoration_table(words, models):
    """Delete one word in ten from ``words`` and score how each model fills the gaps."""
    damaged = delete_tokens(words, rate=0.1, seed=42)
    gap_positions = [i for i, token in enumerate(damaged) if token == DELETED]
    print(f"{len(gap_positions):,} gaps in {len(damaged):,} tokens")
    rows = {}
    for name, model in models.items():
        restored = fill_gaps(damaged, model)
        guesses = [restored[i] for i in gap_positions]
        rows[name] = {
            "words restored": sum(restored[i] == words[i] for i in gap_positions),
            "restoration accuracy": restoration_accuracy(damaged, restored, words),
            "gaps left as <UNK>": np.mean([guess == UNK for guess in guesses]),
        }
    return pd.DataFrame(rows).T.astype({"words restored": int})


BASELINE = "unigram (most common word)"
restorers = {
    "bigram, plain counts": plain_models[2],
    "fivegram, plain counts": plain_models[5],
}
for name, n in [
    ("unigram (most common word)", 1),
    ("bigram with backoff", 2),
    ("trigram with backoff", 3),
    ("fivegram with backoff", 5),
]:
    restorers[name] = AddKBackoffLM(n=n, k=0.01, min_count=1).fit(train_docs)

print("validation plays:")
validation_restoration = restoration_table(validation_words, restorers)
validation_restoration

# %%
# The test plays score only the restorer chosen on validation, and the baseline.
chosen_restorer = validation_restoration["words restored"].idxmax()
print(f"chosen on validation: {chosen_restorer}")
print("test plays:")
test_restoration = restoration_table(
    test_words, {name: restorers[name] for name in dict.fromkeys([BASELINE, chosen_restorer])}
)
test_restoration

# %% [markdown]
# ## Perplexity: how surprised is each model by unseen plays?
#
# Accuracy checks only the single best guess. Perplexity checks how much probability the
# model gave to the word that really came next, averaged over the text. Think of it as
# the number of words the model is torn between at each step. Lower is better. A model
# that gives zero probability to something that happens has infinite perplexity.
#
# Smoothing is the fix for zeros: it moves a little probability to things never seen.
# The add-k model below adds `k` to every count. Take a history seen in training. Words
# that followed it keep their add-k estimate. Add-k also sets some probability aside
# for all other words. That share is split according to the model with one word less of
# history (this is backoff), not equally. A history never seen at all is shortened.
# Words seen only once in training become `<UNK>`. So the model has a probability ready
# for unknown words.
#
# A language model should describe the whole text. So this section keeps the stop words
# ("the", "of", "my") that the restoration task removed. They carry most of the pattern
# from one word to the next. The order `n` and `k` are chosen on the validation plays.
# The test plays are used only once.

# %%
works["all_tokens"] = [clean_text(text, remove_stopwords=False) for text in works["text"]]
print("tokenized")
train_works = works.loc[works["split"] == "train", "all_tokens"].tolist()
validation_works = works.loc[works["split"] == "validation", "all_tokens"].tolist()
test_works = works.loc[works["split"] == "test", "all_tokens"].tolist()

# Fit each order once, then change k in place: the counts do not depend on k
k_values = [1.0, 0.1, 0.01, 0.001]
grid = []
for n in (1, 2, 3, 4):
    model = AddKBackoffLM(n=n, k=k_values[0], min_count=2).fit(train_works)
    for k in k_values:
        model.k = k
        grid.append({"n": n, "k": k, "validation perplexity": model.perplexity(validation_works)})
grid = pd.DataFrame(grid)
grid.pivot(index="k", columns="n", values="validation perplexity")

# %%
fig, ax = plt.subplots(figsize=(7, 4))
for n, order_rows in grid.groupby("n"):
    ax.plot(order_rows["k"], order_rows["validation perplexity"], marker="o", label=f"n = {n}")
ax.set_xscale("log")
ax.set_xlabel("k (added to every count)")
ax.set_ylabel("Validation perplexity")
ax.set_title("Smoothing strength vs perplexity", fontsize=14, fontweight="bold")
ax.legend()
plt.show()

# %%
best = grid.loc[grid["validation perplexity"].idxmin()]
best_n, best_k = int(best["n"]), float(best["k"])

best_model = AddKBackoffLM(n=best_n, k=best_k, min_count=2).fit(train_works)
unsmoothed = AddKBackoffLM(n=best_n, k=0.0, min_count=2).fit(train_works)
unigram = AddKBackoffLM(n=1, k=best_k, min_count=2).fit(train_works)
perplexity = pd.Series({
    f"n={best_n}, k={best_k:g} (chosen on validation)": best_model.perplexity(test_works),
    f"n={best_n}, no smoothing": unsmoothed.perplexity(test_works),
    f"unigram, k={best_k:g}": unigram.perplexity(test_works),
}, name="test perplexity")  # fmt: skip
print(f"vocabulary size (with <UNK> and </s>): {best_model.vocab_size:,}")
perplexity.to_frame()

# %% [markdown]
# ## Characters: predicting the next letter
#
# There are only a few distinct characters: letters, digits, and punctuation. So short
# histories repeat all the time, and counting works far better. First use plain counts
# of every run of five characters in the training lines (no smoothing, no backoff). The
# model predicts the character that most often followed the current four. To save time,
# the character scores use the first 150,000 characters of the validation and test
# lines.


# %%
def text_lines(name, max_chars=None):
    lines = [
        line.strip()
        for text in works.loc[works["split"] == name, "text"]
        for line in text.splitlines()
        if line.strip()
    ]
    if max_chars is None:
        return lines
    kept, total = [], 0
    for line in lines:
        if total >= max_chars:
            break
        kept.append(line)
        total += len(line)
    return kept


train_lines = text_lines("train")
eval_chars = settings.pick(5_000, 150_000)
validation_lines = text_lines("validation", eval_chars)
test_lines = text_lines("test", eval_chars)
distinct_chars = {char for line in train_lines for char in line}
print(f"{sum(map(len, train_lines)):,} training characters, {len(distinct_chars)} distinct")

char_counts = AddKBackoffLM(n=5, k=0, min_count=1, backoff=False).fit(train_lines)
print(f"trained; {len(char_counts.tables[4]):,} distinct four-character histories")

char_results = {
    "validation": char_counts.next_token_accuracy(validation_lines),
    "test": char_counts.next_token_accuracy(test_lines),
}
print({split_name: round(accuracy, 3) for split_name, accuracy in char_results.items()})

# %% [markdown]
# The same add-k backoff model works on characters too. Each line is treated as a
# sequence of characters. Backoff matters less here, because most four-character
# histories were seen. But it gives a perplexity per character. That tells you roughly
# how many characters the model is choosing between at each step. This table compares
# four orders on the validation lines. The order that guesses best there is then scored
# on the test lines, once.

# %%
char_rows = []
for n in (2, 3, 5, 7):
    model = AddKBackoffLM(n=n, k=0.01, min_count=1).fit(train_lines)
    char_rows.append({
        "n": n,
        "validation accuracy": model.next_token_accuracy(validation_lines),
        "validation perplexity per character": model.perplexity(validation_lines),
    })  # fmt: skip
char_table = pd.DataFrame(char_rows).set_index("n")
char_table

# %%
best_char_n = int(char_table["validation accuracy"].idxmax())
best_char_model = AddKBackoffLM(n=best_char_n, k=0.01, min_count=1).fit(train_lines)
print(f"chosen on validation: n = {best_char_n}")
print(f"test accuracy: {best_char_model.next_token_accuracy(test_lines):.3f}")
print(f"test perplexity per character: {best_char_model.perplexity(test_lines):.2f}")

# %%
five_char_model = AddKBackoffLM(n=5, k=0.01, min_count=1).fit(train_lines)
for prompt in ["To be, or not to b", "My lord, I will", "Wherefore art th"]:
    text = prompt
    for _ in range(25):
        text += five_char_model.predict_next(list(text))[0]
    print(f"{prompt!r} -> {text!r}")

# %% [markdown]
# Greedy generation means always taking the most frequent next character after the
# longest history seen in training. From a count model it soon falls into a loop. The
# model knows spelling and common phrases, not meaning.
#
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **Counting alone rarely restores a deleted word.** Of 5,319 gaps in the test plays,
#   the trigram with backoff puts back 158 (3.0%), against 51 (1.0%) for always guessing
#   the most common word. So counting does about three times better than the guess, but
#   still misses about 97 gaps in 100. With stop words removed, one meaningful word says
#   little about the next. The trigram was chosen on the validation plays, so its test
#   score is a fair one.
# * **The restorers with backoff nearly tie.** Of 5,610 gaps in the validation plays,
#   the trigram with backoff restores 171, the fivegram with backoff 166, the bigram
#   with backoff 156, and the plain bigram 150. Gaps of 5 to 21 words in 5,610 are too
#   small to rank these four, so another split of the plays could choose another one.
# * **Longer histories without backoff fail on new text.** 400,848 of the 402,744
#   training runs of five words are distinct. So the plain fivegram model finds no
#   matching history for 99.6% of the validation gaps, answers `<UNK>`, and restores 6
#   words. Backing off to shorter histories brings it back to 166.
# * **Smoothing turns an unusable model into a useful one.** With add-k (k = 0.01,
#   chosen on validation) and backoff, the bigram model's test perplexity is **399**,
#   against 693 for the smoothed unigram model and infinite without smoothing. So at
#   each step the bigram model is torn between about 399 words, and the unigram model
#   between about 693. Without smoothing, some test bigram always has zero probability.
# * **Longer histories do not help add-k smoothing.** With add-k, trigrams and 4-grams
#   did a little worse than bigrams on validation (perplexity 400 and 410 against 374).
#   Add-k is a weak method for long histories. Stronger smoothing methods, such as
#   Kneser-Ney, are not tested here.
# * **Characters are far more predictable than words.** Plain counts of five characters
#   guess the next character right **51.4%** of the time on the test plays (52.6% on
#   validation), out of 98 distinct characters. Short histories of characters repeat all
#   the time, so counting works.
# * **Longer character histories help a little.** Of four orders compared on the
#   validation lines, the smoothed backoff model with n = 7 guesses best. On the test
#   lines it is right 54.4% of the time, against 51.4% for the plain counts of five
#   characters. Its test perplexity is about 5.4: in effect a choice among five
#   characters.
# * **Greedy generation shows the limits.** The models write short phrases that sound
#   right ("to be so much a stranger"), then loop on the most common ending. They know
#   spelling and common phrases, not meaning.
#
# ## Reuse
#
# * Functions: `dskit.nlp.text.clean_text` (with `keep=["<DELETED>"]` for marked gaps),
#   `dskit.nlp.ngram.AddKBackoffLM` (plain counts with `k=0, backoff=False`; add-k
#   smoothing, backoff, perplexity, next-token accuracy), `delete_tokens`, `fill_gaps`,
#   and `restoration_accuracy`.
# * There is no template for this item. The functions above are the part to reuse.
