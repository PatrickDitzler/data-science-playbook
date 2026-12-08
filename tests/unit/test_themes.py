"""Theme finding on made-up sentences with three obvious topics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

from dskit.nlp import themes

TOPICS = {
    "delivery": ["parcel", "delivery", "courier", "arrived", "late", "shipping", "box"],
    "billing": ["invoice", "charged", "refund", "payment", "card", "bill", "fee"],
    "app": ["app", "login", "password", "crash", "screen", "update", "phone"],
}


def make_texts(n_each: int = 40, seed: int = 0):
    rng = np.random.default_rng(seed)
    texts, truth = [], []
    for name, vocab in TOPICS.items():
        for _ in range(n_each):
            texts.append("I wrote because " + " ".join(rng.choice(vocab, size=6)) + " again")
            truth.append(name)
    return texts, truth


@pytest.mark.parametrize("method", themes.METHODS)
def test_find_themes_recovers_three_topics(method):
    texts, truth = make_texts()
    found = themes.find_themes(texts, n_themes=3, method=method, min_df=1)
    assert adjusted_rand_score(truth, found.labels) > 0.9
    top_words = themes.top_words(found, n=5)
    # Each theme's top word belongs to exactly one made-up topic
    for words in top_words.values():
        first_word = words[0].split()[0]
        owners = {name for name, vocab in TOPICS.items() if first_word in vocab}
        assert len(owners) == 1


def test_label_themes_and_examples():
    texts, _ = make_texts()
    found = themes.find_themes(texts, n_themes=3, min_df=1)
    table = themes.label_themes(found)
    assert list(table.index) == [1, 2, 3]
    assert table["texts"].sum() == len(texts)
    examples = themes.example_texts(texts, found, n=2)
    assert examples.groupby("theme").size().tolist() == [2, 2, 2]


def test_contact_details_are_masked():
    text = "Mail me at someone@example.com or call +1 555 123 4567, see https://example.com"
    masked = themes.mask_contact_details(text)
    assert "@" not in masked and "555" not in masked and "https" not in masked


def test_theme_trends_and_growth():
    labels = pd.Series([1, 1, 2, 1, 2, 2, 2, 2])
    dates = pd.to_datetime(["2024-01-05"] * 4 + ["2024-02-05"] * 4)
    shares = themes.theme_trends(labels, dates)
    assert shares.loc[pd.Period("2024-01", "M"), 1] == 75.0
    growth = themes.growth_table(shares, first=1, last=1)
    assert growth.index[0] == 2 and growth.loc[2, "change (points)"] == 75.0
    by_period = themes.theme_trends(labels, ["earlier"] * 4 + ["later"] * 4)
    assert list(by_period.index) == ["earlier", "later"]


def test_choose_n_themes_scores_each_candidate():
    texts, _ = make_texts()
    table = themes.choose_n_themes(texts, candidates=(2, 3, 4))
    assert list(table.index) == [2, 3, 4]
    assert table["silhouette"].idxmax() == 3


def test_unknown_method():
    with pytest.raises(ValueError, match="method must be"):
        themes.find_themes(["a b"], method="magic")


def test_theme_names_do_not_repeat_words():
    from dskit.nlp.themes import name_terms

    assert name_terms(["app", "app keeps", "keeps", "crash", "login"]) == [
        "app keeps",
        "crash",
        "login",
    ]
    assert name_terms(["late", "delivery", "late delivery", "refund"]) == [
        "late",
        "delivery",
        "refund",
    ]
