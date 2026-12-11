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
    assert text.stopwords_name() in {"nltk", "scikit-learn"}


def test_stopwords_name_reports_the_list_in_use(monkeypatch):
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    monkeypatch.setattr(text, "_stopwords", lambda: frozenset(ENGLISH_STOP_WORDS))
    assert text.stopwords_name() == "scikit-learn"
    monkeypatch.setattr(text, "_stopwords", lambda: frozenset({"the", "and"}))
    assert text.stopwords_name() == "nltk"


def test_a_plain_string_review_splits_on_any_white_space():
    counts = classify.feature_counts("Good  movie\tbad\nend")
    assert counts == Counter(["good", "movie", "bad", "end"])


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
    """Split the token lists into positive and negative reviews."""
    positive = [doc for doc, label in zip(tokens, labels) if label == 1]
    negative = [doc for doc, label in zip(tokens, labels) if label == 0]
    return positive, negative


def test_feature_counts_and_score():
    assert classify.feature_counts("a b A") == Counter({"a": 2, "b": 1})
    weights = {"the": [2, 0], "example": [0, -3], "text": [0, 1]}
    assert classify.score("The example text for the demonstration", weights) == [4, -2]


def test_naive_bayes_matches_sklearn_multinomial(reviews):
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.naive_bayes import MultinomialNB

    tokens, labels = reviews
    positive, negative = _split(tokens, labels)
    weights = classify.naive_bayes(positive, negative, alpha=1.0)

    vectorizer = CountVectorizer(analyzer=lambda doc: doc)
    X = vectorizer.fit_transform(tokens)
    sklearn_nb = MultinomialNB(alpha=1.0).fit(X, labels)
    vocab = vectorizer.get_feature_names_out()
    # Columns: class 0, then class 1, the order scikit-learn uses
    our_log_probs = np.array([[weights[word][1], weights[word][0]] for word in vocab])
    assert np.allclose(our_log_probs, sklearn_nb.feature_log_prob_.T)

    # Both classes are equally common here, so the prior term drops out of predictions
    prior_gap = sklearn_nb.class_log_prior_[1] - sklearn_nb.class_log_prior_[0]
    log_prob_gap = sklearn_nb.feature_log_prob_[1] - sklearn_nb.feature_log_prob_[0]
    joint_scores = X @ log_prob_gap + prior_gap
    if abs(prior_gap) < 1e-12:
        assert classify.predict(tokens, weights) == list((joint_scores > 0).astype(int))


def test_naive_bayes_without_smoothing_gives_minus_infinity():
    weights = classify.naive_bayes([["good"]], [["bad"]], alpha=0)
    assert weights["good"][1] == -math.inf
    smoothed = classify.naive_bayes([["good"]], [["bad"]], alpha=1)
    assert np.allclose(smoothed["good"], [math.log(2 / 3), math.log(1 / 3)])


def test_naive_bayes_and_perceptron_learn_synthetic_sentiment(reviews):
    tokens, labels = reviews
    positive, negative = _split(tokens, labels)
    nb_weights = classify.naive_bayes(positive, negative)
    assert classify.accuracy(positive, negative, nb_weights) > 0.8

    weights, history = classify.perceptron(positive, negative, max_epochs=5, return_history=True)
    assert 1 <= len(history) <= 5
    assert history[-1] == classify.accuracy(positive, negative, weights)
    assert history[-1] > 0.8

    first_run = classify.perceptron(positive, negative, max_epochs=2, seed=1)
    assert first_run == classify.perceptron(positive, negative, max_epochs=2, seed=1)


def test_unknown_words_do_not_change_the_score():
    weights = classify.naive_bayes([["good", "fun"]], [["bad", "dull"]])
    assert classify.score(["good", "zebra"], weights) == classify.score(["good"], weights)
    assert classify.predict([["good"], ["bad"]], weights) == [1, 0]


def test_presence_features():
    assert classify.presence_features([["a", "b"]], "pos") == [({"a": True, "b": True}, "pos")]
    assert classify.presence_features(["x y"]) == [{"x": True, "y": True}]


def test_top_words_and_contributions(reviews):
    tokens, labels = reviews
    positive, negative = _split(tokens, labels)
    weights = classify.naive_bayes(positive, negative)
    table = classify.top_words(weights, n=5)
    assert len(table) == 5
    assert set(table["positive word"]) <= set(synthetic.POSITIVE_WORDS)
    assert (table["positive polarity"] > 0).all() and (table["negative polarity"] < 0).all()

    counts = Counter(itertools.chain.from_iterable(tokens))
    rare_free = classify.top_words(weights, n=3, counts=counts, min_count=10**6)
    assert rare_free.empty

    polarity = classify.word_polarity(weights)
    assert polarity["great"] > 0 > polarity["awful"]

    by_word = classify.contributions(["great", "great", "awful", "zebra"], weights)
    assert list(by_word.columns) == ["word", "count", "contribution"]
    assert set(by_word["word"]) == {"great", "awful"}
    great = by_word.set_index("word").loc["great", "contribution"]
    assert np.isclose(great, 2 * polarity["great"])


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
    # No gap to score: not a number, the same answer next_token_accuracy gives for no tokens.
    assert math.isnan(ngram.restoration_accuracy(["the"], ["the"], ["the"]))


@pytest.mark.parametrize("n", [2, 3])
def test_an_unknown_guess_for_an_unknown_word_is_not_counted_as_right(n):
    plain = ngram.AddKBackoffLM(n=n, k=0, min_count=1, backoff=False).fit([TOKENS])
    assert plain.next_token_accuracy([["zebra", "yak", "emu"]]) == 0.0


def test_delete_tokens_is_reproducible():
    tokens = list(range(1000))
    corrupted = ngram.delete_tokens(tokens, rate=0.2, seed=3)
    assert corrupted == ngram.delete_tokens(tokens, rate=0.2, seed=3)
    share = sum(token == ngram.DELETED for token in corrupted) / len(corrupted)
    assert 0.15 < share < 0.25


def test_mle_backoff_model_matches_nltk_conditional_prob_dist():
    from nltk import ConditionalFreqDist, ConditionalProbDist, MLEProbDist

    model = ngram.AddKBackoffLM(n=2, k=0, min_count=1).fit([TOKENS])
    padded = ["<s>", *TOKENS, "</s>"]
    pairs = list(itertools.pairwise(padded))
    counts = ConditionalFreqDist(((previous,), word) for previous, word in pairs)
    nltk_probs = ConditionalProbDist(counts, MLEProbDist)
    ours = [model.prob(word, history) for *history, word in pairs]
    theirs = [nltk_probs[tuple(history)].prob(word) for *history, word in pairs]
    assert np.allclose(ours, theirs)


def test_laplace_counts_match_nltk_lm():
    from nltk.lm import Laplace
    from nltk.lm.preprocessing import padded_everygram_pipeline

    sentences = [line.split() for line in ["a b c a", "b c a b", "c a b c"]]
    model = ngram.AddKBackoffLM(n=2, k=1, min_count=1).fit(sentences)
    train, vocab = padded_everygram_pipeline(2, sentences)
    nltk_model = Laplace(2)
    nltk_model.fit(train, vocab)
    unigram = ngram.AddKBackoffLM(n=1, k=1, min_count=1).fit(sentences)

    for context in ["a", "b", "c", "<s>"]:
        seen = nltk_model.counts[[context]]
        denominator = seen.N() + model.vocab_size
        reserved = 1 - sum((seen[word] + 1) / denominator for word in seen)
        unseen = [word for word in ["a", "b", "c", "</s>", "<UNK>"] if seen[word] == 0]
        unseen_mass = sum(unigram.prob(word) for word in unseen)
        for word in ["a", "b", "c", "</s>"]:
            if seen[word] > 0:  # add-k estimate on NLTK's counts
                expected = (seen[word] + 1) / denominator
            else:  # reserved mass shared in proportion to the unigram model
                expected = reserved * unigram.prob(word) / unseen_mass
            assert np.isclose(model.prob(word, [context]), expected)


@pytest.mark.parametrize("n", [1, 2, 3])
def test_add_k_distribution_sums_to_one(n):
    model = ngram.AddKBackoffLM(n=n, k=0.5, min_count=1).fit([TOKENS])
    vocab = sorted(model.vocab)
    for context in [(), ("the",), ("the", "king"), ("zebra", "unicorn")]:
        assert math.isclose(sum(model.prob(word, context) for word in vocab), 1.0)
    assert model.prob("zebra", ("the",)) == model.prob("<UNK>", ("the",))


def test_backoff_prediction_perplexity_and_accuracy():
    model = ngram.AddKBackoffLM(n=3, k=0.01, min_count=1).fit([TOKENS])
    assert model.predict_next(["the", "king"]) == ["doth"]
    assert model.predict_next(["zebra", "the"]) == ["king"]  # backs off to the bigram
    assert model.predict_next(["zebra", "zebra"]) == ["the"]  # backs off to the unigram

    seen = model.perplexity([TOKENS])
    unseen = model.perplexity([["crown", "the", "see"]])
    assert 1 < seen < unseen
    total, count = model.sequence_logprob(TOKENS)
    assert count == len(TOKENS) + 1 and np.isclose(math.exp(-total / count), seen)
    assert 0 < model.next_token_accuracy([TOKENS]) <= 1
    with pytest.raises(ValueError):
        ngram.AddKBackoffLM(n=0)


def test_character_model_predicts_repeated_text():
    lines = ["abcde abcde abcde"] * 3
    model = ngram.AddKBackoffLM(n=5, k=0, min_count=1, backoff=False).fit(lines)
    assert model.predict_next(list("abcd")) == ["e"]
    assert model.next_token_accuracy(["abcde abcde"]) > 0.8


# HMM tagging


def _tagged_sents(n=150):
    frame = synthetic.make("brown_corpus", n=n)
    by_sentence = frame.groupby("sent_id", sort=True)
    return [list(zip(sentence["word"], sentence["tag"])) for _, sentence in by_sentence]


@pytest.fixture(scope="module")
def taggers():
    from nltk.tag import HiddenMarkovModelTrainer

    sentences = _tagged_sents()
    train, test = sentences[:120], sentences[120:]
    pairs = [pair for sentence in train for pair in sentence]
    states = sorted({tag for _, tag in pairs})
    symbols = sorted({word for word, _ in pairs})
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
    n_states, n_steps = 3, 5
    start = np.log(rng.dirichlet(np.ones(n_states)))
    trans = np.log(rng.dirichlet(np.ones(n_states), size=n_states))
    emit = np.log(rng.uniform(0.01, 1, size=(n_steps, n_states)))
    path, score = hmm.viterbi(start, trans, emit)

    def joint(states):
        """Log score of one state sequence: start, then every move and emission."""
        steps = range(1, n_steps)
        moves = sum(trans[states[t - 1], states[t]] + emit[t, states[t]] for t in steps)
        return start[states[0]] + emit[0, states[0]] + moves

    every_path = itertools.product(range(n_states), repeat=n_steps)
    best = max(every_path, key=joint)
    assert path == list(best)
    assert np.isclose(score, joint(best))
    assert hmm.viterbi(start, trans, np.empty((0, n_states))) == ([], 0.0)


@pytest.mark.parametrize("kind", ["lidstone", "ele"])
def test_viterbi_matches_nltk_best_path(taggers, kind):
    models, test = taggers
    tagger = models[kind]
    decoder = hmm.LogSpaceHMM.from_nltk(tagger)
    sentences = [[word for word, _ in sentence] for sentence in test]
    sentences.append(["the", "zebra", "runs", "."])
    for words in sentences:
        ours, score = decoder.decode(words)
        assert ours == tagger.best_path(words)
        nltk_log2 = tagger.log_probability(list(zip(words, ours)))
        assert np.isclose(score, nltk_log2 * math.log(2))


def test_mle_decoder_on_known_words(taggers):
    models, test = taggers
    decoder = hmm.LogSpaceHMM.from_nltk(models["mle"])
    words = [word for word, _ in test[0]]
    # NLTK stores "log of zero" as -1e300 in float32 arrays, which numpy flags as overflow
    with np.errstate(over="ignore"):
        expected = models["mle"].best_path(words)
    assert decoder.best_path(words) == expected
    tagged = decoder.tag_sents([words])
    assert [word for word, _ in tagged[0]] == words


def test_tag_confusion_and_report_match_sklearn():
    gold = ["NOUN", "VERB", "NOUN", "DET", "NOUN", "ADJ"]
    pred = ["NOUN", "NOUN", "NOUN", "DET", "VERB", "DET"]
    labels = sorted(set(gold) | set(pred))
    matrix = hmm.tag_confusion(gold, pred)
    assert np.array_equal(matrix.to_numpy(), confusion_matrix(gold, pred, labels=labels))
    report = hmm.tag_report(gold, pred)
    precision, recall, f1, support = precision_recall_fscore_support(
        gold, pred, labels=labels, zero_division=0
    )
    assert np.allclose(report.loc[labels, "precision"], precision)
    assert np.allclose(report.loc[labels, "recall"], recall)
    assert np.allclose(report.loc[labels, "f1"], f1)
    assert list(report.loc[labels, "support"]) == list(support)
    assert np.isclose(report.loc["micro avg", "f1"], 3 / 6)
    macro = precision_recall_fscore_support(
        gold, pred, labels=sorted(set(gold)), average="macro", zero_division=0
    )
    assert np.allclose(report.loc["macro avg", ["precision", "recall", "f1"]], macro[:3])
    # By hand: precision over the four true tags is (0 + 1/2 + 2/3 + 0) / 4.
    assert np.isclose(report.loc["macro avg", "precision"], (1 / 2 + 2 / 3) / 4)
    with pytest.raises(ValueError):
        hmm.tag_confusion(gold, pred[:2])


def test_tag_confusion_names_the_tags_missing_from_labels():
    with pytest.raises(ValueError, match="'C'"):
        hmm.tag_confusion(["A", "B", "C"], ["A", "B", "B"], labels=["A", "B"])
    matrix = hmm.tag_confusion(["A", "B"], ["A", "B"], labels=["B", "A", "C"])
    assert list(matrix.index) == ["B", "A", "C"]


def test_flatten_tags():
    sents = [[("a", "DET"), ("dog", "NOUN")], [("ran", "VERB")]]
    assert hmm.flatten_tags(sents) == ["DET", "NOUN", "VERB"]
    assert isinstance(hmm.tag_report(["DET"], ["DET"]), pd.DataFrame)


# Transformer


def test_predict_sentiment_with_a_stub_pipeline():
    from dskit.nlp import transformer

    def stub(texts, batch_size, truncation):
        assert truncation
        labels = ["POSITIVE" if "good" in text else "NEGATIVE" for text in texts]
        return [{"label": label, "score": 0.9} for label in labels]

    predictions = transformer.predict_sentiment(["good film", "bad film"], stub)
    assert list(predictions["label"]) == [1, 0]
    assert np.allclose(predictions["score"], [0.9, 0.1])
    assert predictions["seconds"] >= 0
    lower = transformer.predict_sentiment(
        ["good film", "bad film"], stub, positive_label="positive"
    )
    assert list(lower["label"]) == [1, 0]
    assert np.allclose(lower["score"], [0.9, 0.1])


def test_predict_sentiment_refuses_a_third_label():
    from dskit.nlp import transformer

    def stub(texts, batch_size, truncation):
        return [{"label": label, "score": 0.6} for label in ("positive", "neutral", "negative")]

    with pytest.raises(ValueError, match="two labels"):
        transformer.predict_sentiment(["a", "b", "c"], stub)


def test_load_sentiment_pipeline_returns_none_on_failure(monkeypatch, capsys):
    from dskit.nlp import transformer

    transformers = pytest.importorskip("transformers")

    def boom(*args, **kwargs):
        raise OSError("offline")

    monkeypatch.setattr(transformers, "pipeline", boom)
    assert transformer.load_sentiment_pipeline("any/model") is None
    assert "could not load" in capsys.readouterr().out


def test_is_punctuation_covers_quote_and_dash_tokens():
    assert all(text.is_punctuation(token) for token in [",", "``", "''", "--", "’", "..."])
    assert not any(text.is_punctuation(token) for token in ["a", "7/10", "u.s."])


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
