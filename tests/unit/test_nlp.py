from __future__ import annotations

import itertools
import math
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

from dskit.data import synthetic
from dskit.nlp import classify, hmm, ngram, text

nltk = pytest.importorskip("nltk")


# Text


def test_regex_tokenize_splits_words_and_punctuation():
    assert text.regex_tokenize("It isn't bad, really!") == [
        "It",
        "isn't",
        "bad",
        ",",
        "really",
        "!",
    ]


def test_clean_text_lowercases_and_drops_stopwords_punctuation_and_html():
    tokens = text.clean_text("The film was GREAT!<br /><br />Truly the best.")
    assert tokens == ["film", "great", "truly", "best"]
    assert "the" not in text.clean_text("the")
    assert text.tokenizer_name() in {"nltk", "regex"}


def test_clean_text_keeps_markers_and_options():
    tokens = text.clean_text("My <DELETED> is as boundless as the sea.", keep=["<DELETED>"])
    assert tokens == ["<DELETED>", "boundless", "sea"]
    kept = text.clean_text("The sea.", remove_stopwords=False, remove_punctuation=False)
    assert kept == ["the", "sea", "."]
    assert text.clean_texts(["Good film", "Bad film"]) == [["good", "film"], ["bad", "film"]]


def test_ensure_nltk_without_download_only_reports():
    status = text.ensure_nltk(["punkt_tab", "no_such_resource"], download=False)
    assert status["no_such_resource"] is False
    assert status["punkt_tab"] == text.has_nltk_resource("punkt_tab")


# Classifiers


@pytest.fixture
def reviews():
    frame = synthetic.make("imdb_reviews", n=300)
    tokens = text.clean_texts(frame["text"])
    labels = frame["label"].to_numpy()
    return tokens, labels


def _split(tokens, labels):
    pos = [t for t, y in zip(tokens, labels) if y == 1]
    neg = [t for t, y in zip(tokens, labels) if y == 0]
    return pos, neg


def test_feature_counts_and_score():
    assert classify.feature_counts("a b A") == Counter({"a": 2, "b": 1})
    weights = {"the": [2, 0], "example": [0, -3], "text": [0, 1]}
    assert classify.score("The example text for the demonstration", weights) == [4, -2]


def test_naive_bayes_matches_sklearn_multinomial(reviews):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB

    tokens, labels = reviews
    pos, neg = _split(tokens, labels)
    weights = classify.naive_bayes(pos, neg, alpha=1.0)

    vec = CountVectorizer(analyzer=lambda doc: doc)
    X = vec.fit_transform(tokens)
    nb = MultinomialNB(alpha=1.0).fit(X, labels)
    vocab = vec.get_feature_names_out()
    ours = np.array([[weights[w][1], weights[w][0]] for w in vocab])  # columns: class 0, 1
    assert np.allclose(ours, nb.feature_log_prob_.T)
    # Both classes are equally common here, so the prior term drops out of predictions
    prior_gap = nb.class_log_prior_[1] - nb.class_log_prior_[0]
    joint = X @ (nb.feature_log_prob_[1] - nb.feature_log_prob_[0]) + prior_gap
    if abs(prior_gap) < 1e-12:
        assert classify.predict(tokens, weights) == list((joint > 0).astype(int))


def test_naive_bayes_without_smoothing_gives_minus_infinity():
    weights = classify.naive_bayes([["good"]], [["bad"]], alpha=0)
    assert weights["good"][1] == -math.inf
    smoothed = classify.naive_bayes([["good"]], [["bad"]], alpha=1)
    assert np.allclose(smoothed["good"], [math.log(2 / 3), math.log(1 / 3)])


def test_naive_bayes_and_perceptron_learn_synthetic_sentiment(reviews):
    tokens, labels = reviews
    pos, neg = _split(tokens, labels)
    nb = classify.naive_bayes(pos, neg)
    assert classify.accuracy(pos, neg, nb) > 0.8
    weights, history = classify.perceptron(pos, neg, max_epochs=5, return_history=True)
    assert 1 <= len(history) <= 5
    assert history[-1] == classify.accuracy(pos, neg, weights)
    assert history[-1] > 0.8
    assert classify.perceptron(pos, neg, max_epochs=2, seed=1) == classify.perceptron(
        pos, neg, max_epochs=2, seed=1
    )


def test_unknown_words_do_not_change_the_score():
    weights = classify.naive_bayes([["good", "fun"]], [["bad", "dull"]])
    assert classify.score(["good", "zebra"], weights) == classify.score(["good"], weights)
    assert classify.predict([["good"], ["bad"]], weights) == [1, 0]


def test_presence_features():
    assert classify.presence_features([["a", "b"]], "pos") == [({"a": True, "b": True}, "pos")]
    assert classify.presence_features(["x y"]) == [{"x": True, "y": True}]


def test_top_words_and_contributions(reviews):
    tokens, labels = reviews
    pos, neg = _split(tokens, labels)
    weights = classify.naive_bayes(pos, neg)
    table = classify.top_words(weights, n=5)
    assert len(table) == 5
    assert set(table["positive word"]) <= set(synthetic.POSITIVE_WORDS)
    assert (table["positive polarity"] > 0).all() and (table["negative polarity"] < 0).all()
    counts = Counter(itertools.chain.from_iterable(tokens))
    rare_free = classify.top_words(weights, n=3, counts=counts, min_count=10**6)
    assert rare_free.empty
    polarity = classify.word_polarity(weights)
    assert polarity["great"] > 0 > polarity["awful"]
    contrib = classify.contributions(["great", "great", "awful", "zebra"], weights)
    assert list(contrib.columns) == ["word", "count", "contribution"]
    assert set(contrib["word"]) == {"great", "awful"}
    assert np.isclose(contrib.set_index("word").loc["great", "contribution"], 2 * polarity["great"])


# N-gram models

TOKENS = [
    "the",
    "king",
    "doth",
    "love",
    "the",
    "crown",
    "and",
    "the",
    "king",
    "shall",
    "see",
    "the",
    "queen",
]


def test_plain_counting_model_and_gap_filling():
    plain = ngram.AddKBackoffLM(n=2, k=0, min_count=1, backoff=False).fit([TOKENS])
    assert plain.predict_next(["the"]) == ["king"]
    assert plain.predict_next(["zebra"]) == ["<UNK>"]  # unseen history, no backoff
    backed_off = ngram.AddKBackoffLM(n=2, k=0, min_count=1).fit([TOKENS])
    assert backed_off.predict_next(["zebra"]) == ["the"]  # falls back to the commonest word
    corrupted = ["the", "<DELETED>", "doth", "<DELETED>"]
    restored = ngram.fill_gaps(corrupted, plain)
    assert restored[:3] == ["the", "king", "doth"] and restored[3] == "love"
    assert corrupted[1] == "<DELETED>"  # the input list is left alone
    original = ["the", "king", "doth", "hate"]
    assert ngram.restoration_accuracy(corrupted, restored, original) == 0.5
    with pytest.raises(ValueError):
        ngram.restoration_accuracy(corrupted, restored, original[:2])


def test_delete_tokens_is_reproducible():
    tokens = list(range(1000))
    out = ngram.delete_tokens(tokens, rate=0.2, seed=3)
    assert out == ngram.delete_tokens(tokens, rate=0.2, seed=3)
    share = sum(t == ngram.DELETED for t in out) / len(out)
    assert 0.15 < share < 0.25


def test_mle_backoff_model_matches_nltk_conditional_prob_dist():
    from nltk import ConditionalFreqDist, ConditionalProbDist, MLEProbDist

    lm = ngram.AddKBackoffLM(n=2, k=0, min_count=1).fit([TOKENS])
    padded = ["<s>", *TOKENS, "</s>"]
    pairs = list(itertools.pairwise(padded))
    cpd = ConditionalProbDist(ConditionalFreqDist(((h,), w) for h, w in pairs), MLEProbDist)
    ours = [lm.prob(w, h) for *h, w in pairs]
    theirs = [cpd[tuple(h)].prob(w) for *h, w in pairs]
    assert np.allclose(ours, theirs)


def test_laplace_counts_match_nltk_lm():
    from nltk.lm import Laplace
    from nltk.lm.preprocessing import padded_everygram_pipeline

    sents = [s.split() for s in ["a b c a", "b c a b", "c a b c"]]
    lm = ngram.AddKBackoffLM(n=2, k=1, min_count=1).fit(sents)
    train, vocab = padded_everygram_pipeline(2, sents)
    ref = Laplace(2)
    ref.fit(train, vocab)
    unigram = ngram.AddKBackoffLM(n=1, k=1, min_count=1).fit(sents)
    for context in ["a", "b", "c", "<s>"]:
        seen = ref.counts[[context]]
        reserved = 1 - sum((seen[w] + 1) / (seen.N() + lm.vocab_size) for w in seen)
        unseen = [w for w in ["a", "b", "c", "</s>", "<UNK>"] if seen[w] == 0]
        lower = sum(unigram.prob(w) for w in unseen)
        for word in ["a", "b", "c", "</s>"]:
            if seen[word] > 0:  # add-k estimate on NLTK's counts
                expected = (seen[word] + 1) / (seen.N() + lm.vocab_size)
            else:  # reserved mass shared in proportion to the unigram model
                expected = reserved * unigram.prob(word) / lower
            assert np.isclose(lm.prob(word, [context]), expected)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_add_k_distribution_sums_to_one(n):
    lm = ngram.AddKBackoffLM(n=n, k=0.5, min_count=1).fit([TOKENS])
    vocab = sorted(lm.vocab)
    for context in [(), ("the",), ("the", "king"), ("zebra", "unicorn")]:
        assert math.isclose(sum(lm.prob(w, context) for w in vocab), 1.0)
    assert lm.prob("zebra", ("the",)) == lm.prob("<UNK>", ("the",))


def test_backoff_prediction_perplexity_and_accuracy():
    lm = ngram.AddKBackoffLM(n=3, k=0.01, min_count=1).fit([TOKENS])
    assert lm.predict_next(["the", "king"]) == ["doth"]
    assert lm.predict_next(["zebra", "the"]) == ["king"]  # backs off to the bigram
    assert lm.predict_next(["zebra", "zebra"]) == ["the"]  # backs off to the unigram
    seen = lm.perplexity([TOKENS])
    unseen = lm.perplexity([["crown", "the", "see"]])
    assert 1 < seen < unseen
    total, count = lm.sequence_logprob(TOKENS)
    assert count == len(TOKENS) + 1 and np.isclose(math.exp(-total / count), seen)
    assert 0 < lm.next_token_accuracy([TOKENS]) <= 1
    with pytest.raises(ValueError):
        ngram.AddKBackoffLM(n=0)


def test_character_model_predicts_repeated_text():
    lines = ["abcde abcde abcde"] * 3
    lm = ngram.AddKBackoffLM(n=5, k=0, min_count=1, backoff=False).fit(lines)
    assert lm.predict_next(list("abcd")) == ["e"]
    assert lm.next_token_accuracy(["abcde abcde"]) > 0.8


# HMM tagging


def _tagged_sents(n=150):
    frame = synthetic.make("brown_corpus", n=n)
    return [list(zip(g["word"], g["tag"])) for _, g in frame.groupby("sent_id", sort=True)]


@pytest.fixture(scope="module")
def taggers():
    from nltk.tag import HiddenMarkovModelTrainer

    sents = _tagged_sents()
    train, test = sents[:120], sents[120:]
    states = sorted({t for s in train for _, t in s})
    symbols = sorted({w for s in train for w, _ in s})
    trainer = HiddenMarkovModelTrainer(states=states, symbols=symbols)
    models = {
        "lidstone": trainer.train_supervised(train, estimator=hmm.make_estimator("lidstone", 0.1)),
        "ele": trainer.train_supervised(train, estimator=hmm.make_estimator("ele")),
        "mle": trainer.train_supervised(train, estimator=hmm.make_estimator("mle")),
    }
    return models, test


def test_make_estimator_rejects_bad_input():
    with pytest.raises(ValueError):
        hmm.make_estimator("lidstone")
    with pytest.raises(ValueError):
        hmm.make_estimator("kneser")


def test_viterbi_matches_brute_force():
    rng = np.random.default_rng(0)
    S, T = 3, 5
    start = np.log(rng.dirichlet(np.ones(S)))
    trans = np.log(rng.dirichlet(np.ones(S), size=S))
    emit = np.log(rng.uniform(0.01, 1, size=(T, S)))
    path, score = hmm.viterbi(start, trans, emit)

    def joint(p):
        return (
            start[p[0]]
            + emit[0, p[0]]
            + sum(trans[p[t - 1], p[t]] + emit[t, p[t]] for t in range(1, T))
        )

    best = max(itertools.product(range(S), repeat=T), key=joint)
    assert path == list(best)
    assert np.isclose(score, joint(best))
    assert hmm.viterbi(start, trans, np.empty((0, S))) == ([], 0.0)


@pytest.mark.parametrize("kind", ["lidstone", "ele"])
def test_viterbi_matches_nltk_best_path(taggers, kind):
    models, test = taggers
    tagger = models[kind]
    decoder = hmm.LogSpaceHMM.from_nltk(tagger)
    sentences = [[w for w, _ in s] for s in test] + [["the", "zebra", "runs", "."]]
    for words in sentences:
        ours, score = decoder.decode(words)
        assert ours == tagger.best_path(words)
        nltk_log2 = tagger.log_probability(list(zip(words, ours)))
        assert np.isclose(score, nltk_log2 * math.log(2))


def test_mle_decoder_on_known_words(taggers):
    models, test = taggers
    decoder = hmm.LogSpaceHMM.from_nltk(models["mle"])
    words = [w for w, _ in test[0]]
    # NLTK stores "log of zero" as -1e300 in float32 arrays, which numpy flags as overflow
    with np.errstate(over="ignore"):
        expected = models["mle"].best_path(words)
    assert decoder.best_path(words) == expected
    tagged = decoder.tag_sents([words])
    assert [w for w, _ in tagged[0]] == words


def test_tag_confusion_and_report_match_sklearn():
    gold = ["NOUN", "VERB", "NOUN", "DET", "NOUN", "ADJ"]
    pred = ["NOUN", "NOUN", "NOUN", "DET", "VERB", "DET"]
    labels = sorted(set(gold) | set(pred))
    matrix = hmm.tag_confusion(gold, pred)
    assert np.array_equal(matrix.to_numpy(), confusion_matrix(gold, pred, labels=labels))
    report = hmm.tag_report(gold, pred)
    p, r, f, s = precision_recall_fscore_support(gold, pred, labels=labels, zero_division=0)
    assert np.allclose(report.loc[labels, "precision"], p)
    assert np.allclose(report.loc[labels, "recall"], r)
    assert np.allclose(report.loc[labels, "f1"], f)
    assert list(report.loc[labels, "support"]) == list(s)
    assert np.isclose(report.loc["micro avg", "f1"], 3 / 6)
    macro = precision_recall_fscore_support(
        gold, pred, labels=sorted(set(gold)), average="macro", zero_division=0
    )
    assert np.allclose(report.loc["macro avg", ["precision", "recall", "f1"]], macro[:3])
    # By hand: precision over the four true tags is (0 + 1/2 + 2/3 + 0) / 4.
    assert np.isclose(report.loc["macro avg", "precision"], (1 / 2 + 2 / 3) / 4)
    with pytest.raises(ValueError):
        hmm.tag_confusion(gold, pred[:2])


def test_flatten_tags():
    sents = [[("a", "DET"), ("dog", "NOUN")], [("ran", "VERB")]]
    assert hmm.flatten_tags(sents) == ["DET", "NOUN", "VERB"]
    assert isinstance(hmm.tag_report(["DET"], ["DET"]), pd.DataFrame)


# Transformer


def test_predict_sentiment_with_a_stub_pipeline():
    from dskit.nlp import transformer

    def stub(texts, batch_size, truncation):
        assert truncation
        return [{"label": "POSITIVE" if "good" in t else "NEGATIVE", "score": 0.9} for t in texts]

    out = transformer.predict_sentiment(["good film", "bad film"], stub)
    assert list(out["label"]) == [1, 0]
    assert np.allclose(out["score"], [0.9, 0.1])
    assert out["seconds"] >= 0


def test_load_sentiment_pipeline_returns_none_on_failure(monkeypatch, capsys):
    from dskit.nlp import transformer

    transformers = pytest.importorskip("transformers")

    def boom(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(transformers, "pipeline", boom)
    assert transformer.load_sentiment_pipeline("any/model") is None
    assert "could not load" in capsys.readouterr().out


def test_is_punctuation_covers_quote_and_dash_tokens():
    assert all(text.is_punctuation(t) for t in [",", "``", "''", "--", "’", "..."])
    assert not any(text.is_punctuation(t) for t in ["a", "7/10", "u.s."])


def test_missing_nltk_data_does_not_load_widget_progress_bars(tmp_path):
    """A missing NLTK resource makes NLTK import huggingface_hub, which imports tqdm.auto.

    In Jupyter without ipywidgets, the widget version of tqdm.auto warns on import. This
    happened on the CI runner, which has no NLTK data. Run in a fresh process so the
    check sees the first import.
    """
    import subprocess
    import sys

    code = (
        "import sys, importlib.util, nltk\n"
        "nltk.data.path[:] = []\n"
        "from dskit.nlp import text\n"
        "assert not text.has_nltk_resource('stopwords')\n"
        "if importlib.util.find_spec('ipywidgets') is None and 'tqdm.auto' in sys.modules:\n"
        "    import tqdm.std\n"
        "    assert sys.modules['tqdm.auto'] is tqdm.std\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, cwd=tmp_path, check=False
    )
    assert result.stdout.strip() == "ok", result.stderr
