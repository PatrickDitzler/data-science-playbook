"""Simple word-count sentiment models, built from scratch.

Each model is a dictionary ``{word: [positive_weight, negative_weight]}``. To score a
review, add up ``weight * count`` for its words, once per side. The bigger side wins,
and a tie counts as negative. Reviews are word lists, such as the output of
``dskit.nlp.text.clean_text``. A plain string is lowercased and split on white space.

* ``naive_bayes`` turns word counts into log probabilities. It adds ``alpha`` to every
  count, so a word seen on only one side cannot rule out the other side.
* ``perceptron`` learns the weights by fixing its mistakes, one review at a time.

Words the model never saw add nothing to either score.
"""

from __future__ import annotations

import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd

POS, NEG = 0, 1


def _tokens(review) -> list[str]:
    if isinstance(review, str):
        return review.lower().split()
    return list(review)


def feature_counts(review) -> Counter:
    """Return a count of each word in one review."""
    return Counter(_tokens(review))


def score(review, weights: dict) -> list[float]:
    """Return ``[positive_score, negative_score]`` for one review."""
    totals = [0, 0]

    for word, count in feature_counts(review).items():
        if word in weights:
            totals[POS] = totals[POS] + weights[word][POS] * count
            totals[NEG] = totals[NEG] + weights[word][NEG] * count

    return totals


def predict(reviews: Iterable, weights: dict) -> list[int]:
    """Return a prediction of 1 (positive) or 0 (negative) for every review."""
    predictions = []
    for review in reviews:
        pos_score, neg_score = score(review, weights)
        predictions.append(1 if pos_score > neg_score else 0)
    return predictions


def accuracy(pos_reviews: Sequence, neg_reviews: Sequence, weights: dict) -> float:
    """Return the share of reviews the model labels correctly. A tie counts as wrong.

    ``predict`` calls a tie negative, so it gets a tied negative review right and this
    function does not. The two rules give different scores when reviews tie, which
    happens with the perceptron's whole-number weights.
    """
    correct = 0

    for review in pos_reviews:
        review_score = score(review, weights)
        if review_score[POS] > review_score[NEG]:
            correct += 1

    for review in neg_reviews:
        review_score = score(review, weights)
        if review_score[NEG] > review_score[POS]:
            correct += 1

    return correct / (len(pos_reviews) + len(neg_reviews))


def word_class_counts(pos_reviews: Iterable, neg_reviews: Iterable) -> tuple[Counter, Counter]:
    """Return word counts for the positive reviews and for the negative reviews."""
    pos_counts, neg_counts = Counter(), Counter()
    for review in pos_reviews:
        pos_counts.update(_tokens(review))
    for review in neg_reviews:
        neg_counts.update(_tokens(review))
    return pos_counts, neg_counts


def naive_bayes(pos_reviews: Iterable, neg_reviews: Iterable, alpha: float = 1.0) -> dict:
    """Return Naive Bayes weights: log word probabilities, with ``alpha`` added to each count.

    ``weights[word] = [log P(word | positive), log P(word | negative)]`` where
    ``P(word | class) = (count + alpha) / (total words in class + alpha * vocabulary size)``.
    With ``alpha=0`` a word missing from one side gets ``-inf`` there.
    There is no class prior (log P(class)), so it suits balanced labels only.
    """
    pos_counts, neg_counts = word_class_counts(pos_reviews, neg_reviews)
    total_pos_words = sum(pos_counts.values())
    total_neg_words = sum(neg_counts.values())
    vocab = set(pos_counts) | set(neg_counts)

    pos_denominator = total_pos_words + alpha * len(vocab)
    neg_denominator = total_neg_words + alpha * len(vocab)
    weights = {}
    for word in vocab:
        pos_prob = (pos_counts[word] + alpha) / pos_denominator
        neg_prob = (neg_counts[word] + alpha) / neg_denominator
        weights[word] = [
            math.log(pos_prob) if pos_prob > 0 else -math.inf,
            math.log(neg_prob) if neg_prob > 0 else -math.inf,
        ]
    return weights


def perceptron(
    pos_reviews: Sequence,
    neg_reviews: Sequence,
    *,
    target_accuracy: float = 0.90,
    max_epochs: int = 20,
    seed: int = 42,
    return_history: bool = False,
):
    """Train a perceptron until training accuracy reaches ``target_accuracy``; return weights.

    For each review it gets wrong, it adds the review's word counts to the right side's
    weights and subtracts them from the other side. It shuffles the reviews on each pass
    (epoch). It stops after ``max_epochs`` even if it misses the target.
    """
    rng = random.Random(seed)
    weights = {}
    pos_examples = [(feature_counts(review), POS) for review in pos_reviews]
    neg_examples = [(feature_counts(review), NEG) for review in neg_reviews]
    examples = pos_examples + neg_examples
    for features, _ in examples:
        for word in features:
            weights.setdefault(word, [0, 0])

    history = []
    accuracy_now = 0.0
    while accuracy_now < target_accuracy and len(history) < max_epochs:
        rng.shuffle(examples)
        for feature_vector, label in examples:
            pos_score = sum(weights[word][POS] * count for word, count in feature_vector.items())
            neg_score = sum(weights[word][NEG] * count for word, count in feature_vector.items())

            # Said negative (or tied) but the review is positive
            if pos_score <= neg_score and label == POS:
                for word, count in feature_vector.items():
                    weights[word][POS] += count
                    weights[word][NEG] -= count

            # Said positive (or tied) but the review is negative
            if pos_score >= neg_score and label == NEG:
                for word, count in feature_vector.items():
                    weights[word][POS] -= count
                    weights[word][NEG] += count

        accuracy_now = accuracy(pos_reviews, neg_reviews, weights)
        history.append(accuracy_now)

    return (weights, history) if return_history else weights


def presence_features(tokenized_reviews: Iterable, sentiment=None) -> list:
    """Return reviews as ``{token: True}`` dicts, the input NLTK's classifiers expect.

    With ``sentiment`` given, each item is a ``(features, sentiment)`` training pair.
    """
    feature_extracted_reviews = []

    for review in tokenized_reviews:
        present = {token: True for token in _tokens(review)}
        feature_extracted_reviews.append(present if sentiment is None else (present, sentiment))

    return feature_extracted_reviews


def word_polarity(weights: dict) -> pd.Series:
    """Return positive minus negative weight for every word. Higher means more positive."""
    polarity = {word: pair[POS] - pair[NEG] for word, pair in weights.items()}
    return pd.Series(polarity, dtype=float, name="polarity")


def top_words(
    weights: dict, n: int = 15, counts: Counter | None = None, min_count: int = 1
) -> pd.DataFrame:
    """Return the ``n`` most positive and most negative words.

    Pass ``counts`` (training word counts) and ``min_count`` to skip rare words. Their
    scores swing a lot on little evidence.
    """
    polarity = word_polarity(weights)
    if counts is not None:
        polarity = polarity[[counts[word] >= min_count for word in polarity.index]]
    polarity = polarity[np.isfinite(polarity)]
    most_pos = polarity.nlargest(n)
    most_neg = polarity.nsmallest(n)
    return pd.DataFrame(
        {
            "positive word": most_pos.index,
            "positive polarity": most_pos.to_numpy(),
            "negative word": most_neg.index,
            "negative polarity": most_neg.to_numpy(),
        }
    )


def contributions(review, weights: dict) -> pd.DataFrame:
    """Return how far each word in ``review`` pushed the score positive or negative.

    One row per known word, with its count and ``contribution = count * (positive weight
    - negative weight)``. The biggest pushes, either way, come first.
    """
    rows = [
        (word, count, count * (weights[word][POS] - weights[word][NEG]))
        for word, count in feature_counts(review).items()
        if word in weights
    ]
    frame = pd.DataFrame(rows, columns=["word", "count", "contribution"])
    order = frame["contribution"].abs().sort_values(ascending=False).index
    return frame.loc[order].reset_index(drop=True)
