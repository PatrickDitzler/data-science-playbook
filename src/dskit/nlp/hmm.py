"""Part-of-speech tagging with a hidden Markov model (HMM).

Part-of-speech tagging labels each word as a noun, verb, and so on. An HMM guesses each
tag from the tag before it and the word itself.

* ``make_estimator`` builds the probability estimators that NLTK's
  ``HiddenMarkovModelTrainer`` accepts (maximum likelihood, expected likelihood, Lidstone).
* ``viterbi`` finds the most likely tag sequence. It works with log probabilities so
  long sentences do not round to zero. ``LogSpaceHMM`` runs it on a trained NLTK tagger.
* ``tag_confusion`` and ``tag_report`` score predicted tags against the true ones.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from itertools import chain

import numpy as np
import pandas as pd

LN2 = math.log(2)


def make_estimator(kind: str, gamma: float | None = None):
    """Build an estimator ``f(freqdist, bins) -> ProbDist`` for ``train_supervised``.

    ``kind`` is ``"mle"`` (plain share of counts), ``"ele"`` (add 0.5 to every count) or
    ``"lidstone"`` (add ``gamma``). ``bins`` is the number of possible outcomes. Adding to
    the counts keeps some probability for outcomes never seen in training.
    """
    from nltk.probability import ELEProbDist, LidstoneProbDist, MLEProbDist

    kind = kind.lower()
    if kind == "mle":
        return lambda freqdist, bins: MLEProbDist(freqdist)
    if kind == "ele":
        return lambda freqdist, bins: ELEProbDist(freqdist, bins)
    if kind == "lidstone":
        if gamma is None or gamma <= 0:
            raise ValueError(
                f"gamma is {gamma}, but lidstone adds gamma to every count, so it must be "
                "above 0. Pass gamma > 0."
            )
        return lambda freqdist, bins: LidstoneProbDist(freqdist, gamma, bins)
    raise ValueError(
        f"unknown estimator {kind!r}: only three are built in. Use 'mle', 'ele', or 'lidstone'."
    )


def viterbi(
    log_start: np.ndarray, log_trans: np.ndarray, log_emit: np.ndarray
) -> tuple[list[int], float]:
    """Find the most likely state sequence of an HMM, using log probabilities.

    Parameters
    ----------
    log_start : (S,) log P(first state = s)
    log_trans : (S, S) log P(next state = j | state = i), rows are ``i``
    log_emit  : (T, S) log P(observation t | state s) for the observed sequence

    Returns the state indices of the best path and its log probability. ``-inf`` entries
    (impossible events) are fine. Ties go to the lowest state index.
    """
    log_start = np.asarray(log_start, dtype=float)
    log_trans = np.asarray(log_trans, dtype=float)
    log_emit = np.asarray(log_emit, dtype=float)
    n_steps, n_states = log_emit.shape
    if n_steps == 0:
        return [], 0.0

    best = np.empty((n_steps, n_states))  # best log prob of any path ending in s at t
    back = np.zeros((n_steps, n_states), dtype=int)  # previous state on that path
    best[0] = log_start + log_emit[0]
    for t in range(1, n_steps):
        # candidates[i, j]: best path to i at t-1, then move i -> j
        candidates = best[t - 1][:, None] + log_trans
        back[t] = np.argmax(candidates, axis=0)
        best[t] = candidates[back[t], np.arange(n_states)] + log_emit[t]

    path = [int(np.argmax(best[-1]))]
    for t in range(n_steps - 1, 0, -1):
        path.append(int(back[t, path[-1]]))
    path.reverse()
    return path, float(best[-1, path[-1]])


class LogSpaceHMM:
    """An HMM tagger stored as numpy arrays of log probabilities.

    Start: how likely each tag is first. Transition: how likely one tag follows another.
    Emission: how likely each tag produces a word. Words not seen in training use
    ``unknown_logprob``.
    """

    def __init__(self, states, log_start, log_trans, emission, unknown_logprob):
        self.states = list(states)
        self.log_start = np.asarray(log_start, dtype=float)
        self.log_trans = np.asarray(log_trans, dtype=float)
        self.emission = emission  # word -> (S,) array
        self.unknown_logprob = np.asarray(unknown_logprob, dtype=float)

    @classmethod
    def from_nltk(cls, tagger) -> LogSpaceHMM:
        """Copy the probabilities out of a trained ``nltk.tag.HiddenMarkovModelTagger``.

        NLTK gives an event with probability zero a very large finite penalty, not
        ``-inf``, and that is kept on purpose. The best path is then the one with the
        fewest impossible events, so one unseen word does not wipe out the whole sentence.
        """
        states = list(tagger._states)
        symbols = list(tagger._symbols)

        def natural_logprob(dist, item):
            return dist.logprob(item) * LN2  # NLTK stores log base 2

        def emission_row(word):
            return np.array([natural_logprob(tagger._outputs[state], word) for state in states])

        def transition_row(from_state):
            return [
                natural_logprob(tagger._transitions[from_state], to_state) for to_state in states
            ]

        log_start = np.array([natural_logprob(tagger._priors, state) for state in states])
        log_trans = np.array([transition_row(from_state) for from_state in states])
        emission = {word: emission_row(word) for word in symbols}
        unseen = object()  # a symbol no estimator has seen
        unknown = emission_row(unseen)
        return cls(states, log_start, log_trans, emission, unknown)

    def emission_logprob(self, word) -> np.ndarray:
        """Return the log probability of ``word`` under each tag."""
        return self.emission.get(word, self.unknown_logprob)

    def best_path(self, words: Sequence) -> list:
        """Return the most likely tags for ``words``."""
        return self.decode(words)[0]

    def decode(self, words: Sequence) -> tuple[list, float]:
        """Return the best tags and their natural-log probability."""
        log_emit = np.array([self.emission_logprob(word) for word in words]).reshape(
            len(words), len(self.states)
        )
        path, score = viterbi(self.log_start, self.log_trans, log_emit)
        return [self.states[state] for state in path], score

    def tag_sents(self, sentences: Sequence[Sequence]) -> list[list[tuple]]:
        """Return ``[(word, tag), ...]`` for every sentence."""
        return [list(zip(sentence, self.best_path(sentence))) for sentence in sentences]


def flatten_tags(tagged_sents: Sequence[Sequence[tuple]]) -> list:
    """Return all tags from a list of tagged sentences, in order."""
    return [tag for _, tag in chain.from_iterable(tagged_sents)]


def tag_confusion(
    gold: Sequence, predicted: Sequence, labels: Sequence | None = None
) -> pd.DataFrame:
    """Return counts of true tags (rows) against predicted tags (columns).

    ``labels`` sets the order of the rows and columns. It must hold every tag that appears.
    """
    if len(gold) != len(predicted):
        raise ValueError(
            f"gold has {len(gold)} tags and predicted has {len(predicted)}, so they cannot "
            "be paired. Pass one predicted tag for each true tag."
        )
    seen = set(gold) | set(predicted)
    labels = sorted(seen) if labels is None else list(labels)
    missing = sorted(seen - set(labels), key=str)
    if missing:
        raise ValueError(
            f"labels leaves out {missing}, but those tags appear in gold or predicted, so "
            "they have no row or column. Add them to labels, or pass labels=None."
        )
    index = {tag: i for i, tag in enumerate(labels)}
    matrix = np.zeros((len(labels), len(labels)), dtype=int)
    for true_tag, predicted_tag in zip(gold, predicted):
        matrix[index[true_tag], index[predicted_tag]] += 1
    return pd.DataFrame(
        matrix,
        index=pd.Index(labels, name="true"),
        columns=pd.Index(labels, name="predicted"),
    )


def tag_report(gold: Sequence, predicted: Sequence, labels: Sequence | None = None) -> pd.DataFrame:
    """Return a score table for each tag, plus overall averages.

    Precision: share of predicted tags that are right. Recall: share of true tags found.
    F1 balances the two. Support: how often the tag truly appears. The macro average
    covers only the tags that truly appear, so a tag that is predicted but never true is
    left out of it (scikit-learn's default would count it as a zero).
    """
    confusion = tag_confusion(gold, predicted, labels).to_numpy()
    true_positives = np.diag(confusion).astype(float)
    predicted_totals = confusion.sum(axis=0)
    support = confusion.sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        precision = np.where(predicted_totals > 0, true_positives / predicted_totals, 0.0)
        recall = np.where(support > 0, true_positives / support, 0.0)
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0.0)
    labels = sorted(set(gold) | set(predicted)) if labels is None else list(labels)
    report = pd.DataFrame(
        {"precision": precision, "recall": recall, "f1": f1, "support": support},
        index=pd.Index(labels, name="tag"),
    )
    accuracy = true_positives.sum() / max(len(gold), 1)
    report.loc["micro avg"] = [accuracy, accuracy, accuracy, len(gold)]
    observed = support > 0
    report.loc["macro avg"] = [
        precision[observed].mean(),
        recall[observed].mean(),
        f1[observed].mean(),
        len(gold),
    ]
    report["support"] = report["support"].astype(int)
    return report
