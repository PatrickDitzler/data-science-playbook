# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Part-of-speech tagging with a hidden Markov model: why smoothing decides the score
#
# A program that reads text often needs to know which words are nouns and which are
# verbs. Every new text holds words the program never saw, and it must guess a tag for
# each. This notebook shows how much that one choice moves the score.
#
# A part-of-speech tag says what job a word does in a sentence: noun, verb, adjective,
# and so on. A hidden Markov model (HMM) guesses these tags. It treats the tags as
# hidden and the words as what you can see.
#
# The model needs two tables of probabilities:
#
# * how likely each tag is to follow the tag before it;
# * how likely each tag is to produce each word.
#
# You fill both tables by counting a corpus, a large collection of text where people
# have already tagged every word. To tag a new sentence, the Viterbi algorithm finds the
# most likely sequence of tags.
#
# The practical question: what probability should the model give a word it never saw
# with a tag during training? Smoothing is the usual answer: it moves a little
# probability from seen words to unseen ones, so nothing gets exactly zero.
#
# This notebook trains the same model four ways and measures how each choice changes
# accuracy, the share of words tagged right, especially on new words. The four ways are
# maximum likelihood (no smoothing), expected likelihood, and Lidstone smoothing at two
# strengths. It also builds its own Viterbi decoder and checks it against the one in
# NLTK, a standard Python language toolkit.
#
# **Data:** the Brown corpus (Francis and Kucera, 1961-1979; distributed with NLTK for
# research use). It uses the news, editorial, and review sections, tagged with a simple
# set of 12 tags.

# %%
import time
from collections import Counter, defaultdict

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from nltk.tag import HiddenMarkovModelTrainer
from sklearn.model_selection import GroupShuffleSplit

from dskit.data import load_dataset
from dskit.nlp.hmm import LogSpaceHMM, flatten_tags, make_estimator, tag_confusion, tag_report

pd.set_option("display.precision", 3)

# %% [markdown]
# ## Load the corpus

# %%
corpus = load_dataset("brown_corpus")
corpus = corpus[corpus["category"].isin(["news", "editorial", "reviews"])]
brown_tagged_sentences = [
    list(zip(group["word"], group["tag"])) for _, group in corpus.groupby("sent_id", sort=True)
]
print(f"Number of sentences: {len(brown_tagged_sentences):,}")
print(f"Example sentence: {brown_tagged_sentences[0][:12]}")

# %%
# Lowercasing merges "The" and "the". It also drops capitals, the best clue that an
# unseen word is a proper noun.
lowercase_tagged_sentences = [
    [(word.lower(), tag) for word, tag in sentence] for sentence in brown_tagged_sentences
]
print(f"Lowercase sentence check: {lowercase_tagged_sentences[0][:12]}")

# %% [markdown]
# ## Explore
#
# A token is one word or punctuation mark in the text. Nouns, verbs, punctuation, and
# prepositions make up most tokens.
#
# Tagging is hard because many common words can take more than one tag. "That" can be a
# determiner, a pronoun, or a conjunction, depending on context. The model picks the
# right one by looking at which tag usually follows the tag before it.

# %%
tokens = pd.DataFrame(
    [pair for sentence in lowercase_tagged_sentences for pair in sentence], columns=["word", "tag"]
)
tag_share = tokens["tag"].value_counts(normalize=True)

fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(x=tag_share.index, y=tag_share.to_numpy(), hue=tag_share.index, legend=False,
            palette="colorblind", ax=ax)  # fmt: skip
ax.set_xlabel("Universal tag")
ax.set_ylabel("Share of tokens")
ax.set_title("Tag frequencies", fontsize=14, fontweight="bold")
plt.show()

# %%
tags_per_word = tokens.groupby("word")["tag"].nunique()
ambiguous = tags_per_word[tags_per_word > 1].index
print(f"{len(tags_per_word):,} word types; {len(ambiguous):,} carry more than one tag")
print(f"share of tokens that are ambiguous words: {tokens['word'].isin(ambiguous).mean():.1%}")
tokens[tokens["word"].isin(["that", "to", "more", "back"])].groupby("word")[
    "tag"
].value_counts().unstack(fill_value=0)

# %% [markdown]
# ## Split by blocks of sentences, then build the vocabulary from training only
#
# The model learns from training sentences and is scored on test sentences it never saw.
# That shows how it does on new text.
#
# Sentences from one article share names, places, and topics. A random split by sentence
# puts parts of the same article in both train and test. Test words then look more
# familiar than they would on a new article. The corpus has no article id, but its
# sentences are stored in article order. So you cut it into contiguous blocks of 50
# sentences and split by block.
#
# Build the word list and tag list from the training sentences only. If you used all
# sentences, the model would "know" every test word in advance. Smoothing would then
# set aside probability for exactly those words, and the test score would look too good.

# %%
BLOCK_SIZE = 50
blocks = np.arange(len(lowercase_tagged_sentences)) // BLOCK_SIZE
outer = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=42)
train_idx, test_idx = next(outer.split(lowercase_tagged_sentences, groups=blocks))
train_data = [lowercase_tagged_sentences[i] for i in train_idx]
test_data = [lowercase_tagged_sentences[i] for i in test_idx]
train_blocks, test_blocks = blocks[train_idx], blocks[test_idx]

unique_words = set()
unique_tags = set()

for sentence in train_data:
    for word, tag in sentence:
        unique_words.add(word)
        unique_tags.add(tag)

word_dictionary = list(unique_words)
tag_set = sorted(unique_tags)

test_words = [word for sentence in test_data for word, _ in sentence]
oov = np.array([word not in unique_words for word in test_words])
print(f"train {len(train_data):,} sentences in {len(set(train_blocks))} blocks, "
      f"test {len(test_data):,} sentences in {len(set(test_blocks))} blocks")  # fmt: skip
print(f"{len(word_dictionary):,} training words, {len(tag_set)} tags")
print(f"test tokens never seen in training: {oov.mean():.1%}")

# %% [markdown]
# ## Choose the Lidstone gamma on a validation split
#
# Lidstone smoothing adds a constant gamma to every count. Pick gamma without touching
# the test set. Hold out 20% of the training blocks as a validation split, fit on the
# rest and score the held-out part. The test set is then used once, for the final
# scores. Choosing on the test set would make its score look better than it will be on
# new text.

# %%
inner = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=0)
fit_idx, val_idx = next(inner.split(train_data, groups=train_blocks))
fit_data = [train_data[i] for i in fit_idx]
val_data = [train_data[i] for i in val_idx]
fit_trainer = HiddenMarkovModelTrainer(
    states=sorted({t for s in fit_data for _, t in s}),
    symbols=sorted({w for s in fit_data for w, _ in s}),
)
val_gold = np.array(flatten_tags(val_data))
val_scores = {}
for gamma in [1.0, 0.5, 0.1, 0.03, 0.01, 0.001]:
    hmm = LogSpaceHMM.from_nltk(
        fit_trainer.train_supervised(fit_data, estimator=make_estimator("lidstone", gamma))
    )
    val_pred = np.array([t for s in val_data for t in hmm.best_path([w for w, _ in s])])
    val_scores[gamma] = float(np.mean(val_pred == val_gold))
best_gamma = max(val_scores, key=val_scores.get)
print(f"validation: {len(fit_data):,} sentences to fit, {len(val_data):,} to score")
print(f"chosen gamma: {best_gamma}")
pd.Series(val_scores, name="validation accuracy").rename_axis("gamma").to_frame()

# %% [markdown]
# ## Train four models
#
# All four count the same way. They differ in how they turn counts into probabilities.
#
# * **MLE** (maximum likelihood): count divided by total. An unseen word gets zero.
# * **ELE** (expected likelihood): add 0.5 to every count before dividing.
# * **Lidstone, gamma = 0.1 and 0.01**: add a smaller number. Seen words keep more of
#   their probability and unseen words get less. If validation picked another gamma,
#   that model is trained as well.
#
# The model chosen on validation is called `best_name` below.

# %%
trainer = HiddenMarkovModelTrainer(states=tag_set, symbols=word_dictionary)
estimators = {
    "MLE": make_estimator("mle"),
    "ELE": make_estimator("ele"),
    **{f"Lidstone {g:g}": make_estimator("lidstone", g) for g in sorted({0.1, 0.01, best_gamma})},
}
best_name = f"Lidstone {best_gamma:g}"
models = {
    name: trainer.train_supervised(train_data, estimator=est) for name, est in estimators.items()
}
decoders = {name: LogSpaceHMM.from_nltk(model) for name, model in models.items()}

# %% [markdown]
# ## A log-space Viterbi decoder, checked against NLTK
#
# `dskit.nlp.hmm.viterbi` walks through the sentence one word at a time. For each tag
# at each word, it keeps the best score so far and the tag that came before. At the end
# it follows those links back to read off the best sequence.
#
# It adds logarithms instead of multiplying probabilities. Multiplying many small
# numbers in a long sentence gives a result too small for the computer to store.
#
# On the smoothed models it should match NLTK's `best_path` exactly. The MLE model is
# left out of this check. With MLE, every unseen word ties under all tags. The two
# decoders break ties differently, so this check would compare tie-breaking, not
# decoding.

# %%
check = [[word for word, _ in sentence] for sentence in test_data[:300]]
for name in [n for n in decoders if n != "MLE"]:
    start = time.perf_counter()
    ours = [decoders[name].best_path(s) for s in check]
    t_ours = time.perf_counter() - start
    start = time.perf_counter()
    theirs = [models[name].best_path(s) for s in check]
    t_theirs = time.perf_counter() - start
    agree = np.mean([a == b for a, b in zip(ours, theirs)])
    print(f"{name:14s} identical tag sequences: {agree:.1%}  "
          f"(dskit {t_ours:.1f}s, NLTK {t_theirs:.1f}s)")  # fmt: skip

# %% [markdown]
# ## Tag the test set and evaluate

# %%
# The model must see the words only, so strip the true tags off.
test_sentences = [[word for word, _ in sentence] for sentence in test_data]
predictions = {name: decoder.tag_sents(test_sentences) for name, decoder in decoders.items()}


# %% [markdown]
# A baseline is a simple method any real model has to beat.
# Two baselines need no HMM at all. "Always NOUN" tags every word with the most common
# tag. "Most frequent tag" looks up each word's most common training tag. It tags
# unseen words NOUN. A tagger is only worth its cost if it beats the lookup.

# %%
tag_counts = defaultdict(Counter)
for sentence in train_data:
    for word, tag in sentence:
        tag_counts[word][tag] += 1
most_frequent = {word: counts.most_common(1)[0][0] for word, counts in tag_counts.items()}
baselines = {
    "baseline: always NOUN": [[(w, "NOUN") for w in s] for s in test_sentences],
    "baseline: most frequent tag": [
        [(w, most_frequent.get(w, "NOUN")) for w in s] for s in test_sentences
    ],
}


# %%
def share(values):
    """Share of True values in a list, or NaN when the list is empty."""
    return float(np.mean(values)) if len(values) else np.nan


gold = np.array(flatten_tags(test_data))
sentence_has_oov = [any(word not in unique_words for word in s) for s in test_sentences]
rows = {}
for name, tagged in {**baselines, **predictions}.items():
    pred = np.array(flatten_tags(tagged))
    report = tag_report(gold, pred, labels=tag_set)
    correct_sents = [[t for _, t in p] == [t for _, t in g] for p, g in zip(tagged, test_data)]
    rows[name] = {
        "accuracy": report.loc["micro avg", "f1"],
        "macro F1": report.loc["macro avg", "f1"],
        "accuracy, known words": share(pred[~oov] == gold[~oov]),
        "accuracy, unseen words": share(pred[oov] == gold[oov]),
        "sentences fully correct": np.mean(correct_sents),
    }
summary = pd.DataFrame(rows).T
summary = pd.concat(
    [summary.loc[list(baselines)], summary.loc[list(predictions)].sort_values("accuracy")[::-1]]
)
summary

# %% [markdown]
# ### How sure are these accuracies?
#
# The test set is one sample of text. Another sample would give slightly different
# scores. To see how much they could move, resample the test blocks with replacement
# 2,000 times. This is called the bootstrap. Each draw gives a new accuracy. The middle
# 95% of draws is a 95% interval: a range that likely holds the true score.
#
# Differences are computed on the same draws, so they are paired. An interval that spans
# zero means you cannot tell the two taggers apart.

# %%
correct = {
    name: np.array(flatten_tags(tagged)) == gold
    for name, tagged in {**baselines, **predictions}.items()
}
correct["NOUN rule on " + best_name] = np.where(
    oov, gold == "NOUN", np.array(flatten_tags(predictions[best_name])) == gold
)
token_block = np.repeat(test_blocks, [len(s) for s in test_sentences])
block_ids, token_block_pos = np.unique(token_block, return_inverse=True)
block_correct = {
    name: np.bincount(token_block_pos, weights=c, minlength=len(block_ids))
    for name, c in correct.items()
}
block_len = np.bincount(token_block_pos, minlength=len(block_ids))
rng = np.random.default_rng(0)
draws = rng.integers(0, len(block_ids), size=(2000, len(block_ids)))
boot_acc = {
    name: c[draws].sum(axis=1) / block_len[draws].sum(axis=1) for name, c in block_correct.items()
}


def interval(values):
    low, high = np.percentile(values, [2.5, 97.5])
    return {"95% low": low, "95% high": high}


comparisons = {
    f"{best_name} minus most frequent tag": (best_name, "baseline: most frequent tag"),
    "Lidstone 0.1 minus Lidstone 0.01": ("Lidstone 0.1", "Lidstone 0.01"),
    f"{best_name} minus ELE": (best_name, "ELE"),
    f"NOUN rule on {best_name} minus {best_name}": ("NOUN rule on " + best_name, best_name),
    f"NOUN rule on {best_name} minus most frequent tag": (
        "NOUN rule on " + best_name,
        "baseline: most frequent tag",
    ),
}
point = {name: float(c.mean()) for name, c in correct.items()}
intervals = pd.DataFrame(
    {name: {"estimate": point[name], **interval(boot_acc[name])} for name in correct}
    | {
        label: {"estimate": point[a] - point[b], **interval(boot_acc[a] - boot_acc[b])}
        for label, (a, b) in comparisons.items()
    }
).T
intervals.loc[:, ["estimate", "95% low", "95% high"]].mul(100).round(2).rename(
    columns=lambda c: c + " (%)"
)

# %%
fig, ax = plt.subplots(figsize=(8, 4))
summary[["accuracy, known words", "accuracy, unseen words"]].plot.bar(ax=ax, rot=0)
ax.set_ylabel("Tagging accuracy")
ax.set_ylim(0, 1)
ax.set_title("Known vs unseen words", fontsize=14, fontweight="bold")
plt.show()

# %% [markdown]
# Next, look at the model chosen on validation one tag at a time:
#
# * precision, the share of words given a tag that really have it;
# * recall, the share of words with a tag that the model finds;
# * F1, one score that balances the two.
#
# The confusion matrix below counts every pairing of true tag and chosen tag. Rows are
# true tags, columns are the tags the model chose. Everything off the diagonal is a
# mix-up.

# %%
best_pred = flatten_tags(predictions[best_name])
print(best_name)
tag_report(gold, best_pred, labels=tag_set)

# %%
confusion = tag_confusion(gold, best_pred, labels=tag_set)
fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(confusion, annot=True, fmt="d", cmap="Blues", cbar=False, ax=ax,
            annot_kws={"fontsize": 7})  # fmt: skip
ax.set_xlabel("Predicted tag")
ax.set_ylabel("True tag")
ax.set_title(f"Confusion matrix: {best_name}", fontsize=14, fontweight="bold")
plt.show()

# %%
errors = confusion.where(~np.eye(len(confusion), dtype=bool), 0)  # mistakes only
errors.stack().sort_values(ascending=False).head(6).rename("count").to_frame()

# %% [markdown]
# ## Why smoothing matters
#
# Under maximum likelihood, a word never seen in training has probability zero under
# every tag. So every tag sequence for the sentence has probability zero. What happens
# next depends on the decoder, not on the model. Here, the log of zero is stored as a
# huge negative number (NLTK's -1e300). Ordinary log probabilities vanish next to it.
#
# * Before the first unseen word, the decoder has already ranked the tags normally.
# * At the unseen word, every tag ties. This decoder breaks ties by taking the first tag
#   in alphabetical order, which is `.` (punctuation).
# * After it, the decoder can no longer compare probabilities. It can only count
#   impossible steps, such as a word never seen with a tag.
#
# The next two tables check this.

# %%
# The tag each model gives the words it never saw
pd.DataFrame(
    {
        name: pd.Series(np.array(flatten_tags(tagged))[oov]).value_counts()
        for name, tagged in predictions.items()
    }
).fillna(0).astype(int).sort_values(best_name, ascending=False)

# %%
# Known words before and after the first unseen word in their sentence
position = []  # "before", "after", or "no unseen word", one entry per test token
for sentence in test_sentences:
    first = next((i for i, w in enumerate(sentence) if w not in unique_words), None)
    for i in range(len(sentence)):
        position.append("no unseen word" if first is None
                        else "before" if i < first else "after")  # fmt: skip
position = np.array(position)

pd.DataFrame({
    name: {where: share(pred[(position == where) & ~oov] == gold[(position == where) & ~oov])
           for where in ["before", "after", "no unseen word"]}
    for name, pred in ((n, np.array(flatten_tags(t))) for n, t in predictions.items())
}).T.add_prefix("known words, ")  # fmt: skip

# %% [markdown]
# Ranking survives before the first unseen word: MLE does as well as the smoothed models
# there. After it, MLE falls behind. So the zero does not wipe out the whole sentence.
# It makes the unseen word and everything after it depend on tie-breaking.
#
# ### A trivial baseline for unseen words
#
# Most new words in news text are nouns: names, places, and rare objects. So a rule that
# needs no model at all is "tag every unseen word NOUN". Both baselines already use it.
# Any smoothing method should be compared with it.

# %%
best_pred_array = np.array(flatten_tags(predictions[best_name]))
noun_rule = best_pred_array.copy()
noun_rule[oov] = "NOUN"  # keep the chosen model's tags for known words
baseline = pd.DataFrame(
    {
        "accuracy, unseen words": {
            **{name: summary.loc[name, "accuracy, unseen words"] for name in summary.index},
            f"{best_name}, unseen words set to NOUN": share(noun_rule[oov] == gold[oov]),
        },
        "accuracy, all words": {
            **{name: summary.loc[name, "accuracy"] for name in summary.index},
            f"{best_name}, unseen words set to NOUN": share(noun_rule == gold),
        },
    }
)
baseline

# %% [markdown]
# ### What smoothing does
#
# Smoothing gives every unseen word a small probability under each tag. Tags that
# produced few words in training get a larger share. The decoder can then rely on tag
# order. After a determiner and an adjective, an unknown word is probably a noun.
#
# How much you add is a trade-off. ELE adds 0.5 to every count. The vocabulary has
# eighteen thousand words. So each tag gives a large share of its probability to words
# it never produced. Unseen words are tagged best, but known words worse. The Lidstone
# settings add far less and keep the estimates for seen words sharp.
#
# The table below shows the probability each tag gives a word it never saw. Add-k
# smoothing (adding a constant k to every count, as ELE and Lidstone do) gives the most
# to tags seen least often in training. The rare `X` tag (foreign words) gets the most,
# and NOUN gets the least. So the HMM pushes new words away from
# NOUN, the tag they most often have. That gap is what the NOUN rule fills.

# %%
# Probability each smoothed model gives a word it never saw, by tag
pd.DataFrame(
    {name: np.exp(decoders[name].unknown_logprob) for name in decoders if name != "MLE"},
    index=decoders[best_name].states,
).sort_values(best_name, ascending=False)

# %%
sentence_accuracy = pd.DataFrame({
    name: {
        "sentences with an unseen word": share([
            [t for _, t in p] == [t for _, t in g]
            for p, g, has in zip(predictions[name], test_data, sentence_has_oov) if has
        ]),
        "sentences without": share([
            [t for _, t in p] == [t for _, t in g]
            for p, g, has in zip(predictions[name], test_data, sentence_has_oov) if not has
        ]),
    }
    for name in predictions
}).T  # fmt: skip
print(f"test sentences with at least one unseen word: {np.mean(sentence_has_oov):.1%}")
sentence_accuracy

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
# The test set is 38 blocks of 50 sentences, held out by block. Accuracy is the share of
# test words tagged right. The ranges in brackets are 95% bootstrap intervals over test
# blocks: the true score likely lies inside. "Points" means percentage points.
#
# * **A word lookup beats every plain HMM.** Tagging each word with its most frequent
#   training tag, and unseen words NOUN, scores **92.5%** (91.96 to 93.08), against
#   26.9% for tagging every word NOUN. The best HMM, Lidstone with gamma = 0.1, scores
#   **91.1%** (90.40 to 91.82), so the lookup is 1.39 points ahead (0.80 to 1.98). That
#   interval stays above zero, so the lead holds across resamples.
# * **The HMM only wins once you add the NOUN rule.** Lidstone 0.1 with every unseen
#   word set to NOUN scores **93.6%**, 2.41 points above plain Lidstone 0.1 (1.91 to
#   2.94). It is 1.02 points above the lookup (0.83 to 1.22), so it tags about 1 more
#   word in 100 right.
# * **Light smoothing is best among the HMMs.** Validation on held-out training blocks
#   picked gamma = 0.1 (91.4%, against 91.1% for 0.03). On test, gamma = 0.1 beats
#   0.01 by 0.47 points (0.21 to 0.72) and ELE by 1.10 points (0.89 to 1.31). ELE gets
#   90.0% and unsmoothed maximum likelihood 86.3%, against 92.5% for the lookup.
# * **Most test sentences hold a word the model never saw.** Only 7.8% of test tokens
#   never appeared in training, yet 70.6% of test sentences contain at least one. So
#   the guess for unseen words touches most sentences.
# * **Maximum likelihood gets no sentence with an unseen word fully right.** Every
#   unseen word gets probability zero under every tag, so all tags tie, and this decoder
#   picks the first tag, `.`, for all of them. Known words before the first unseen word
#   are still ranked normally (96.6%), but after it they fall to 90.6%, against 96.4%
#   for Lidstone 0.1. So the 86.3% describes this decoder's tie-breaking, not the model.
# * **Add-k smoothing is a weak model of new words.** The NOUN rule scores 62.2% on
#   unseen words, while ELE, the best HMM there, gets 39.6% and Lidstone 0.1 gets 31.2%.
#   Every smoothed model gives NOUN the lowest probability for an unseen word, though
#   NOUN is the tag new words most often have.
# * **Stronger smoothing helps new words but hurts known ones.** Among the smoothed
#   models, ELE is best on unseen words and worst on known words (94.3% vs 96.2 to
#   96.3%). Known words are most of the text, so they matter more.
# * **On macro F1 the lookup also ranks first.** Macro F1 averages the F1 of each tag,
#   so a rare tag counts as much as a common one. The lookup gets 0.881, Lidstone 0.1
#   0.853, ELE 0.845, and MLE 0.829. Accuracy stays the target metric here.
# * **The remaining errors are classic mix-ups.** The most common are nouns tagged as
#   adjectives (283), nouns tagged as punctuation (280), and verbs tagged as nouns
#   (224).
# * **The rare `X` tag (foreign words) is often wrong.** Its precision is only 0.269:
#   about a quarter of the words given `X` really are foreign words. Under Lidstone 0.1
#   it takes 193 unseen words, and under gamma = 0.01 it takes 681, more than any other
#   tag.
# * **The home-made decoder matches NLTK.** It gives the same tags as NLTK's
#   `best_path` on 100% of 300 checked sentences for every smoothed model. It is many
#   times faster than NLTK in the timings above, because it builds the probability
#   tables once. Timings depend on the computer that runs the notebook.
#
# ## Reuse
#
# * Functions: `dskit.nlp.hmm.make_estimator` (MLE, ELE, and Lidstone estimators for
#   NLTK's trainer), `viterbi` and `LogSpaceHMM` (the home-made decoder, for any
#   trained NLTK HMM), `flatten_tags`, `tag_confusion`, and `tag_report` (precision,
#   recall, F1, and averages for each tag).
# * There is no template for this item. The functions above are the part to reuse.
