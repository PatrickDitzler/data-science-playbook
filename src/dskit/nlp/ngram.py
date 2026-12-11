"""Language models that predict the next word or character by counting.

A token is one unit of text: a word or a single character. An n-gram is a run of n
tokens in a row. ``AddKBackoffLM`` counts n-grams in training
text and predicts the next token from the ``n - 1`` before it. It works on words or
characters.

* With ``k = 0`` and ``backoff=False`` it is the plain counting model: the most common
  next token after the exact history, or ``<UNK>`` if that history never appeared.
* With ``k > 0`` it adds k to every count so unseen tokens keep some chance. With
  ``backoff=True`` (the default) it falls back to a shorter history when the full one
  was never seen. It also reports perplexity, a score of how surprised the model is by
  new text (lower is better).

``delete_tokens``, ``fill_gaps``, and ``restoration_accuracy`` set up and score a
word-restoration task: blank out some words, then let a model guess them back.
"""

from __future__ import annotations

import collections
import math
import random
from collections import Counter
from collections.abc import Iterable, Sequence

DELETED = "<DELETED>"
BOS, EOS, UNK = "<s>", "</s>", "<UNK>"


def delete_tokens(tokens: Sequence, rate: float = 0.1, seed: int = 42) -> list:
    """Return a copy of ``tokens`` with a random ``rate`` share replaced by ``<DELETED>``."""
    rng = random.Random(seed)
    return [DELETED if rng.random() < rate else token for token in tokens]


def fill_gaps(tokens: Sequence, model) -> list:
    """Return the tokens with each ``<DELETED>`` replaced by ``model``'s best guess, in order.

    ``model`` is a fitted ``AddKBackoffLM``. Each filled-in word becomes part of the
    history for later gaps. Near the start, the history is padded with ``<s>``.
    """
    filled = list(tokens)
    for i, token in enumerate(filled):
        if token == DELETED:
            filled[i] = model.predict_next(filled[max(0, i - model.n + 1) : i])[0]
    return filled


def restoration_accuracy(corrupted: Sequence, restored: Sequence, original: Sequence) -> float:
    """Return the share of ``<DELETED>`` gaps where the restored token matches the original.

    With no gap to score it returns NaN, as ``next_token_accuracy`` does with no tokens.
    """
    if not len(corrupted) == len(restored) == len(original):
        raise ValueError(
            f"corrupted, restored, and original have {len(corrupted)}, {len(restored)}, and "
            f"{len(original)} tokens, so they cannot be lined up. Pass three equal-length lists."
        )
    gaps = [i for i, token in enumerate(corrupted) if token == DELETED]
    if not gaps:
        return math.nan
    return sum(restored[i] == original[i] for i in gaps) / len(gaps)


class AddKBackoffLM:
    """n-gram language model that adds ``k`` to counts and backs off to shorter histories.

    The history ``h`` is the previous ``n - 1`` tokens. If ``h`` was seen in training:

    * a word seen after ``h`` gets ``(count(h, w) + k) / (count(h) + k * V)``;
    * the leftover probability, ``k * (V - distinct words seen after h) / (count(h) + k * V)``,
      goes to all other words. It is split in line with the model one token shorter
      (Katz-style backoff), not equally.

    If ``h`` was never seen, the model drops its oldest token and tries again. With no
    history left it uses ``(count(w) + k) / (N + k * V)``. ``V`` counts every token the
    model can predict: the training words, ``</s>``, and ``<UNK>``. Tokens seen fewer than
    ``min_count`` times become ``<UNK>``. With ``k > 0`` the probabilities after each
    history sum to one. With ``k = 0`` the model uses plain counts.

    ``backoff`` only changes ``predict_next``. With ``backoff=False`` it answers ``<UNK>``
    when the full history was never seen, instead of trying a shorter one.
    """

    def __init__(self, n: int = 3, k: float = 0.01, min_count: int = 2, backoff: bool = True):
        if n < 1:
            raise ValueError(f"n is {n}, but an n-gram needs at least 1 token. Pass n >= 1.")
        self.n, self.min_count, self.backoff = n, min_count, backoff
        self.k = k

    @property
    def k(self) -> float:
        """Return the amount added to every count."""
        return self._k

    @k.setter
    def k(self, value: float) -> None:
        if value < 0:
            raise ValueError(f"k is {value}, but a count cannot go below zero. Pass k = 0 or more.")
        self._k = value
        self._alpha = {}  # cached backoff weights depend on k, so clear them

    def fit(self, sequences: Iterable[Sequence]) -> AddKBackoffLM:
        """Count the n-grams in ``sequences`` (lists of tokens) and return the model."""
        sequences = [list(sequence) for sequence in sequences]
        counts = Counter(token for sequence in sequences for token in sequence)
        kept = {token for token, count in counts.items() if count >= self.min_count}
        self.vocab = kept | {EOS, UNK}

        # tables[order][history of that length] -> Counter of next tokens
        self.tables = [collections.defaultdict(Counter) for _ in range(self.n)]
        for sequence in sequences:
            padded = self._pad(sequence)
            for i in range(self.n - 1, len(padded)):
                word = padded[i]
                for order in range(self.n):
                    self.tables[order][tuple(padded[i - order : i])][word] += 1
        self.totals = [
            {history: sum(next_counts.values()) for history, next_counts in table.items()}
            for table in self.tables
        ]
        self._alpha = {}
        return self

    def _map(self, token):
        return token if token in self.vocab or token == BOS else UNK

    def _pad(self, tokens: Sequence) -> list:
        return [BOS] * (self.n - 1) + [self._map(token) for token in tokens] + [EOS]

    @property
    def vocab_size(self) -> int:
        """Return how many tokens the model can predict, ``</s>`` and ``<UNK>`` included."""
        return len(self.vocab)

    def _history(self, context: Sequence) -> tuple:
        context = [self._map(token) for token in context][-(self.n - 1) :] if self.n > 1 else []
        return tuple([BOS] * (self.n - 1 - len(context)) + context)

    def _seen_order(self, history: tuple) -> int:
        """Return the length of the longest tail of ``history`` seen in training."""
        for order in range(len(history), 0, -1):
            if history[len(history) - order :] in self.totals[order]:
                return order
        return 0

    def prob(self, word, context: Sequence = ()) -> float:
        """Return ``P(word | context)``. Only the last ``n - 1`` context tokens count."""
        return self._prob(self._map(word), self._history(context))

    def _prob(self, word, history: tuple) -> float:
        order = len(history)
        vocab_size = self.vocab_size
        if order == 0:
            denominator = self.totals[0].get((), 0) + self.k * vocab_size
            return (self.tables[0][()][word] + self.k) / denominator if denominator else 0.0
        if history not in self.totals[order]:
            return self._prob(word, history[1:])
        count = self.tables[order][history][word]
        if count > 0:
            return (count + self.k) / (self.totals[order][history] + self.k * vocab_size)
        return self._backoff_weight(history) * self._prob(word, history[1:])

    def _backoff_weight(self, history: tuple) -> float:
        """Return the scale that shares ``history``'s leftover probability like the shorter model."""
        if history not in self._alpha:
            seen = self.tables[len(history)][history]
            reserved = self.k * (self.vocab_size - len(seen))
            reserved /= self.totals[len(history)][history] + self.k * self.vocab_size
            lower_unseen = 1.0 - sum(self._prob(word, history[1:]) for word in seen)
            self._alpha[history] = reserved / lower_unseen if lower_unseen > 1e-12 else 0.0
        return self._alpha[history]

    def logprob(self, word, context: Sequence = ()) -> float:
        """Return the natural log of ``P(word | context)``, or -inf when it is 0."""
        probability = self.prob(word, context)
        return math.log(probability) if probability > 0 else -math.inf

    def predict_next(self, context: Sequence = (), top_n: int = 1) -> list:
        """Return the ``top_n`` most frequent next tokens after the longest history seen.

        It leaves out ``<UNK>`` and ``</s>``. It counts, so ``k`` does not change the answer.
        """
        history = self._history(context)
        # Without backoff, only the full history counts. If it was never seen: <UNK>.
        orders = range(self._seen_order(history), -1, -1) if self.backoff else [len(history)]
        for order in orders:
            tail = history[len(history) - order :]
            continuations = self.tables[order].get(tail, Counter())
            candidates = [
                token
                for token, _ in continuations.most_common(top_n + 2)
                if token not in (UNK, EOS)
            ]
            if candidates:
                return candidates[:top_n]
        return [UNK]

    def sequence_logprob(self, sequence: Sequence) -> tuple[float, int]:
        """Return the total natural-log probability of ``sequence`` (with ``</s>``) and its length."""
        padded = self._pad(sequence)
        total = 0.0
        for i in range(self.n - 1, len(padded)):
            total += self.logprob(padded[i], padded[i - self.n + 1 : i] if self.n > 1 else ())
        return total, len(padded) - (self.n - 1)

    def next_token_accuracy(self, sequences: Iterable[Sequence]) -> float:
        """Return the share of tokens (not counting ``</s>``) that ``predict_next`` gets right.

        A guess of ``<UNK>`` is never right, even when the true token is unknown to the model.
        """
        correct = total = 0
        for sequence in sequences:
            raw = list(sequence)
            padded = self._pad(raw)[:-1]
            for i in range(self.n - 1, len(padded)):
                history = padded[i - self.n + 1 : i] if self.n > 1 else ()
                guess = self.predict_next(history)[0]
                # Compare with the raw token: two unknowns are not a match.
                correct += guess != UNK and guess == raw[i - (self.n - 1)]
                total += 1
        return correct / total if total else math.nan

    def perplexity(self, sequences: Iterable[Sequence]) -> float:
        """Return the perplexity, ``exp(-mean log P)`` over every predicted token (lower is better)."""
        total, count = 0.0, 0
        for sequence in sequences:
            log_prob, length = self.sequence_logprob(sequence)
            total += log_prob
            count += length
        return math.exp(-total / count) if count else math.nan
