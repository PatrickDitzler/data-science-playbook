"""Find the main themes in a pile of short texts, and see which themes grow or shrink.

No language model is used. Each text becomes word counts, weighted so that rare words
count for more than common ones (TF-IDF). Themes then come from one of two methods:

* ``"nmf"``: topic modeling (non-negative matrix factorization). Each text is a mix of
  themes, and it is labeled with its strongest one.
* ``"kmeans"``: squeeze the word counts into a few summary columns (TruncatedSVD), then
  group similar texts.

Both always return the number of themes you ask for, even if the text has fewer real
themes. Read the top words and example texts before you trust a theme.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.cluster import KMeans
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import normalize

from dskit.nlp.text import clean_text

METHODS = ("nmf", "kmeans")
EMAIL = re.compile(r"\S+@\S+")
URL = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
PHONE = re.compile(r"\+?\d[\d\s().-]{7,}\d")


def mask_contact_details(text: str) -> str:
    """Return text with email addresses, links, and phone numbers masked, so none show.

    A missing value (``None`` or NaN) comes back as an empty string.
    """
    if not isinstance(text, str):
        return ""
    text = EMAIL.sub("[email]", text)
    text = URL.sub("[link]", text)
    return PHONE.sub("[phone]", text)


# Polite and filler words turn up in every kind of message,
# so they never name a theme.
FILLER_WORDS = frozenset(
    [
        "thanks",
        "thank",
        "anyone",
        "know",
        "would",
        "like",
        "could",
        "also",
        "please",
        "get",
        "one",
        "use",
        "hi",
        "hello",
        "help",
        "really",
        "need",
        "want",
        "think",
        "see",
        "way",
        "something",
        "anything",
        "make",
        "even",
        "much",
        "well",
        "still",
    ]
)
WORD = re.compile(r"^[a-z][a-z-]*[a-z]$")


def words(text: str) -> list[str]:
    """Return lowercase words of 3+ letters, without stop words, filler, or contact details."""
    for pattern in (EMAIL, URL, PHONE):
        text = pattern.sub(" ", text)
    # The word splitter cuts "can't" into "ca" and "n't".
    # WORD drops such scraps and numbers.
    return [
        word
        for word in clean_text(text)
        if len(word) > 2 and WORD.match(word) and word not in FILLER_WORDS
    ]


def tfidf_features(
    texts, max_features: int = 5000, min_df: int = 2, max_df: float = 0.5
) -> tuple[sparse.csr_matrix, TfidfVectorizer]:
    """Return word and two-word-phrase counts, weighted by how unusual each is, and the vectorizer.

    Words in more than ``max_df`` of the texts are dropped: they appear everywhere, so
    they cannot tell themes apart. Words in fewer than ``min_df`` texts are dropped too.
    """
    vectorizer = TfidfVectorizer(
        tokenizer=words,
        token_pattern=None,
        lowercase=False,
        ngram_range=(1, 2),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
    )
    return vectorizer.fit_transform(list(texts)), vectorizer


@dataclass
class Themes:
    """The result of :func:`find_themes`."""

    labels: pd.Series  # theme number for each text, 1 to n. 0 means no usable words.
    strength: pd.Series  # how strongly each text belongs to its theme (higher is clearer)
    profile: np.ndarray  # one row per theme: the weight of every word in that theme
    vocabulary: np.ndarray  # the word or phrase for each column of ``profile``
    features: sparse.csr_matrix  # the TF-IDF matrix the themes were found from
    method: str

    @property
    def n_themes(self) -> int:
        """Return how many themes were found."""
        return self.profile.shape[0]


def _reduce(features, seed: int, n_components: int = 100) -> np.ndarray:
    """Return the word counts compressed to at most ``n_components`` columns, rows of length 1."""
    if min(features.shape) < 3:  # too small to compress: TruncatedSVD needs 2+ columns
        return normalize(features.toarray())
    n_components = max(2, min(n_components, features.shape[1] - 1, features.shape[0] - 1))
    svd = TruncatedSVD(n_components=n_components, random_state=seed)
    return normalize(svd.fit_transform(features))


def find_themes(
    texts,
    n_themes: int = 8,
    method: str = "nmf",
    seed: int = 42,
    max_features: int = 5000,
    min_df: int = 2,
) -> Themes:
    """Find ``n_themes`` themes in ``texts`` with ``method`` ("nmf" or "kmeans"); return them."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}.")
    features, vectorizer = tfidf_features(texts, max_features=max_features, min_df=min_df)
    return _fit_themes(features, vectorizer.get_feature_names_out(), n_themes, method, seed)


def _fit_themes(features, vocabulary, n_themes, method, seed, reduced=None) -> Themes:
    """Fit one candidate using the same word counts and dimensions as its rivals."""
    empty = np.asarray(features.sum(axis=1)).ravel() == 0

    if method == "nmf":
        model = NMF(n_components=n_themes, init="nndsvda", random_state=seed, max_iter=500)
        weights = model.fit_transform(features)
        labels = weights.argmax(axis=1) + 1
        strength = weights.max(axis=1)
        profile = model.components_
    else:
        if reduced is None:
            reduced = _reduce(features, seed)
        model = KMeans(n_clusters=n_themes, n_init=10, random_state=seed)
        labels = model.fit_predict(reduced) + 1
        # A theme's profile is the average word weight of its texts.
        theme_means = [
            np.asarray(features[labels == theme].mean(axis=0)).ravel()
            for theme in range(1, n_themes + 1)
        ]
        profile = np.vstack(theme_means)
        centers = normalize(model.cluster_centers_)
        strength = (reduced * centers[labels - 1]).sum(axis=1)

    labels = np.where(empty, 0, labels)
    strength = np.where(empty, 0.0, strength)
    return Themes(
        labels=pd.Series(labels, name="theme"),
        strength=pd.Series(strength, name="strength"),
        profile=profile,
        vocabulary=vocabulary,
        features=features,
        method=method,
    )


def top_words(themes: Themes, n: int = 8) -> dict[int, list[str]]:
    """Return the ``n`` words or phrases with the most weight in each theme."""
    order = np.argsort(-themes.profile, axis=1)[:, :n]
    return {
        i + 1: [str(themes.vocabulary[column]) for column in row] for i, row in enumerate(order)
    }


def name_terms(words: list[str], n: int = 3) -> list[str]:
    """Return the first ``n`` words that add something new.

    A word pair is skipped when both its words are already in the name, and a single word
    is skipped when an earlier pair holds it. So "app, app keeps, keeps" gives "app keeps".
    """
    picked: list[str] = []
    for word in words:
        parts = set(word.split())
        used = {part for term in picked for part in term.split()}
        if parts <= used:
            continue
        if len(parts) > 1:  # a pair replaces the single words it contains
            picked = [term for term in picked if term not in parts]
        picked.append(word)
        if len(picked) == n:
            break
    return picked


def label_themes(themes: Themes, n_words: int = 8, name_words: int = 3) -> pd.DataFrame:
    """Return one row per theme: a short name from its top words, its size, and its top words.

    The name is only a starting point. Read the examples and rename it in plain words.
    """
    tops = top_words(themes, n_words)
    counts = themes.labels.value_counts()
    total = len(themes.labels)
    rows = [
        {
            "theme": theme,
            "name": " / ".join(name_terms(tops[theme], name_words)),
            "texts": int(counts.get(theme, 0)),
            "share %": round(100 * counts.get(theme, 0) / total, 1),
            "top words": ", ".join(tops[theme]),
        }
        for theme in range(1, themes.n_themes + 1)
    ]
    return pd.DataFrame(rows).set_index("theme")


def example_texts(texts, themes: Themes, n: int = 3, max_chars: int = 300) -> pd.DataFrame:
    """Return the ``n`` texts that fit each theme best, shortened, contact details masked.

    Within a theme the best fit comes first.
    """
    frame = pd.DataFrame(
        {"theme": themes.labels, "strength": themes.strength, "text": list(texts)},
        index=themes.labels.index,
    )
    frame = frame[frame["theme"] > 0].sort_values("strength", ascending=False)
    best = frame.groupby("theme", sort=True).head(n)
    best = best.sort_values(["theme", "strength"], ascending=[True, False], kind="stable")
    best["text"] = [
        _shorten(" ".join(mask_contact_details(text).split()), max_chars) for text in best["text"]
    ]
    return best[["theme", "text"]].reset_index(drop=True)


def _shorten(text: str, max_chars: int) -> str:
    """Return ``text`` cut at a word break to fit ``max_chars``, with "..." when cut."""
    return text if len(text) <= max_chars else text[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def choose_n_themes(
    texts, candidates=(4, 6, 8, 10), method: str = "nmf", seed: int = 42, n_words: int = 5
) -> pd.DataFrame:
    """Try several numbers of themes and return a score for each, so the choice is visible.

    The score is the silhouette score on compressed word counts: higher means texts sit
    closer to their own theme than to others. It is a guide, not an answer.
    """
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, not {method!r}.")
    features, vectorizer = tfidf_features(texts)
    vocabulary = vectorizer.get_feature_names_out()
    n_texts = features.shape[0]
    reduced = _reduce(features, seed)
    rng = np.random.default_rng(seed)
    sample = rng.choice(n_texts, size=min(n_texts, 3000), replace=False)
    rows = []
    for n_themes in candidates:
        themes = _fit_themes(features, vocabulary, n_themes, method, seed, reduced)
        labels = themes.labels.to_numpy()[sample]
        keep = labels > 0
        score = (
            silhouette_score(reduced[sample][keep], labels[keep], metric="cosine")
            if 1 < len(set(labels[keep])) < keep.sum()
            else float("nan")
        )
        tops = top_words(themes, n_words)
        rows.append(
            {
                "themes": n_themes,
                "silhouette": round(float(score), 3),
                "smallest theme %": round(
                    100 * themes.labels[themes.labels > 0].value_counts().min() / n_texts, 1
                ),
                "top words of each theme": " | ".join(
                    ", ".join(theme_words[:3]) for theme_words in tops.values()
                ),
            }
        )
    return pd.DataFrame(rows).set_index("themes")


def theme_trends(labels: pd.Series, when, freq: str = "M") -> pd.DataFrame:
    """Return the share of texts in each theme for each time period, in percent.

    ``when`` is either dates (grouped by ``freq``, such as "M" for month) or period
    names such as "earlier" and "later", kept in the order they first appear.
    """
    when = pd.Series(list(when), index=labels.index)
    if pd.api.types.is_datetime64_any_dtype(when):
        if when.dt.tz is not None:  # periods carry no time zone, so drop it and keep local time
            when = when.dt.tz_localize(None)
        when = when.dt.to_period(freq)
    else:
        when = pd.Categorical(when, categories=list(dict.fromkeys(when)), ordered=True)
    keep = labels > 0
    table = pd.crosstab(pd.Series(when, index=labels.index)[keep], labels[keep], normalize="index")
    table.index.name, table.columns.name = "period", "theme"
    return (100 * table).round(1)


def growth_table(shares: pd.DataFrame, first: int = 3, last: int = 3) -> pd.DataFrame:
    """Return how each theme's share changed from the first ``first`` periods to the last.

    The change is in percentage points: from 10% to 15% is +5. Sorted from most growth down.
    With fewer than ``first + last`` periods, both windows shrink to half the periods, so
    no period is counted at the start and at the end.
    """
    half = max(len(shares) // 2, 1)
    first, last = min(first, half), min(last, half)
    start = shares.iloc[:first].mean()
    end = shares.iloc[-last:].mean()
    table = pd.DataFrame({"share at start %": start, "share at end %": end})
    table["change (points)"] = table["share at end %"] - table["share at start %"]
    return table.round(1).sort_values("change (points)", ascending=False)
