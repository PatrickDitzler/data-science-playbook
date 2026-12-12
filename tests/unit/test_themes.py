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
    # Within a theme, the text that fits best comes first.
    ranked = themes.example_texts(texts, found, n=3, max_chars=10_000)
    strength = dict(zip(texts, found.strength))
    for _, group in ranked.groupby("theme"):
        fits = [strength[text] for text in group["text"]]
        assert fits == sorted(fits, reverse=True)


def test_contact_details_are_masked():
    text = "Mail me at someone@example.com or call +1 555 123 4567, see https://example.com"
    masked = themes.mask_contact_details(text)
    assert "@" not in masked and "555" not in masked and "https" not in masked


def test_links_in_capitals_are_masked():
    assert themes.mask_contact_details("see HTTPS://Example.com/x") == "see [link]"
    assert themes.mask_contact_details("WWW.EXAMPLE.COM") == "[link]"


@pytest.mark.parametrize("missing", [None, float("nan"), pd.NA])
def test_a_missing_text_is_masked_to_an_empty_string(missing):
    assert themes.mask_contact_details(missing) == ""


def test_theme_trends_and_growth():
    labels = pd.Series([1, 1, 2, 1, 2, 2, 2, 2])
    dates = pd.to_datetime(["2024-01-05"] * 4 + ["2024-02-05"] * 4)
    shares = themes.theme_trends(labels, dates)
    assert shares.loc[pd.Period("2024-01", "M"), 1] == 75.0
    growth = themes.growth_table(shares, first=1, last=1)
    assert growth.index[0] == 2 and growth.loc[2, "change (points)"] == 75.0
    by_period = themes.theme_trends(labels, ["earlier"] * 4 + ["later"] * 4)
    assert list(by_period.index) == ["earlier", "later"]


def test_growth_windows_shrink_when_they_would_overlap():
    shares = pd.DataFrame({1: [10.0, 20.0, 30.0, 40.0], 2: [90.0, 80.0, 70.0, 60.0]})
    growth = themes.growth_table(shares, first=3, last=3)
    # Two periods on each side: (30 + 40) / 2 - (10 + 20) / 2.
    assert growth.loc[1, "change (points)"] == 20.0
    one_period = themes.growth_table(shares.iloc[:1], first=1, last=1)
    assert one_period["change (points)"].tolist() == [0.0, 0.0]


def test_theme_trends_takes_dates_with_a_time_zone(recwarn):
    labels = pd.Series([1, 1, 2, 2])
    dates = pd.to_datetime(["2024-01-05", "2024-01-06", "2024-02-05", "2024-02-06"], utc=True)
    shares = themes.theme_trends(labels, dates)
    assert list(shares.index) == [pd.Period("2024-01", "M"), pd.Period("2024-02", "M")]
    assert not [warning for warning in recwarn if "timezone" in str(warning.message)]


def test_kmeans_themes_on_a_one_word_vocabulary():
    texts = ["refund refund", "refund", "refund refund refund", "refund"] * 2
    # Only the pair "refund refund" survives pruning: one column, too few to compress.
    found = themes.find_themes(texts, n_themes=1, method="kmeans", min_df=1)
    assert found.features.shape[1] == 1
    assert found.labels.tolist() == [1, 0, 1, 0] * 2


def test_choose_n_themes_scores_each_candidate():
    texts, _ = make_texts()
    table = themes.choose_n_themes(texts, candidates=(2, 3, 4))
    assert list(table.index) == [2, 3, 4]
    assert table["silhouette"].idxmax() == 3


@pytest.mark.parametrize("method", themes.METHODS)
def test_candidates_share_one_pass_over_the_messages(method, monkeypatch):
    from unittest.mock import Mock

    texts, _ = make_texts()
    expected = themes.find_themes(texts, n_themes=3, method=method)
    counts = Mock(wraps=themes.tfidf_features)
    reduce = Mock(wraps=themes._reduce)
    monkeypatch.setattr(themes, "tfidf_features", counts)
    monkeypatch.setattr(themes, "_reduce", reduce)
    table = themes.choose_n_themes(iter(texts), candidates=(2, 3, 4), method=method)
    assert counts.call_count == reduce.call_count == 1
    words = themes.top_words(expected, n=3).values()
    assert table.loc[3, "top words of each theme"] == " | ".join(", ".join(row) for row in words)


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
