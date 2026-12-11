"""Split text into words (tokenizing) and clean it.

Stop words are common words like "the" and "and" that carry little meaning.
``clean_text`` uses NLTK's word splitter and stop-word list when they are installed.
Without them, for example on a fresh machine or in automated tests, it uses a simple pattern
splitter and scikit-learn's stop-word list. Nothing downloads unless you call
``ensure_nltk``.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from functools import lru_cache

from dskit._progress import plain_progress_bars

#: NLTK resources this module uses, mapped to where NLTK looks for them
NLTK_RESOURCES = {
    "punkt_tab": "tokenizers/punkt_tab/english/",
    "stopwords": "corpora/stopwords",
}

HTML_BREAK = re.compile(r"<br\s*/?>", re.IGNORECASE)
# Words (apostrophes and hyphens inside are fine), numbers, or single punctuation marks
TOKEN_RE = re.compile(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*|[^\sA-Za-z0-9]")


def has_nltk_resource(name: str) -> bool:
    """Return True if the NLTK resource ``name`` (a key of ``NLTK_RESOURCES``) is installed."""
    try:
        import nltk

        plain_progress_bars()  # a missing resource makes NLTK import huggingface_hub
        nltk.data.find(NLTK_RESOURCES.get(name, name))
    except (ImportError, LookupError):
        return False
    return True


def ensure_nltk(names: Iterable[str] = ("punkt_tab", "stopwords"), download: bool = True) -> dict:
    """Check NLTK resources and download missing ones if allowed. Returns ``{name: available}``."""
    status = {}
    for name in names:
        available = has_nltk_resource(name)
        if not available and download:
            try:
                import nltk

                nltk.download(name, quiet=True)
                available = has_nltk_resource(name)
            except Exception:  # noqa: BLE001 - offline or nltk missing
                available = False
        status[name] = available
    _tokenizer.cache_clear()
    _stopwords.cache_clear()
    return status


@lru_cache(maxsize=1)
def _tokenizer():
    if has_nltk_resource("punkt_tab"):
        from nltk.tokenize import word_tokenize

        return word_tokenize
    return regex_tokenize


@lru_cache(maxsize=1)
def _stopwords() -> frozenset:
    if has_nltk_resource("stopwords"):
        from nltk.corpus import stopwords

        return frozenset(stopwords.words("english"))
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return frozenset(ENGLISH_STOP_WORDS)


def regex_tokenize(text: str) -> list[str]:
    """Split ``text`` into words and single punctuation marks, without NLTK data."""
    return TOKEN_RE.findall(text)


def is_punctuation(token: str) -> bool:
    """Return True for tokens with no letter or digit, such as ``,``, ``--``, or curly quotes."""
    return not any(char.isalnum() for char in token)


def tokenizer_name() -> str:
    """Return the name of the word splitter ``clean_text`` uses: ``"nltk"`` or ``"regex"``."""
    return "regex" if _tokenizer() is regex_tokenize else "nltk"


def stopwords_name() -> str:
    """Return the stop-word list ``clean_text`` uses: ``"nltk"`` or ``"scikit-learn"``.

    The two lists differ, and so do the two word splitters, so print both names beside
    any result that depends on cleaned text.
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return "scikit-learn" if _stopwords() == ENGLISH_STOP_WORDS else "nltk"


def clean_text(
    text: str,
    *,
    remove_stopwords: bool = True,
    remove_punctuation: bool = True,
    keep: Iterable[str] = (),
) -> list[str]:
    """Split ``text`` into lowercase words and drop punctuation and stop words.

    Punctuation is any token with no letter or digit, so curly quotes and dashes go too.
    ``keep`` lists markers, such as ``"<DELETED>"``, that must come through whole. They
    are swapped for a plain placeholder word first, then put back.
    """
    stop_words = _stopwords() if remove_stopwords else frozenset()

    # The splitter would break markers like <DELETED> apart, so hide them first
    placeholders = {}
    for i, marker in enumerate(keep):
        placeholder = f"keepmarker{i}placeholder"
        text = text.replace(marker, f" {placeholder} ")
        placeholders[placeholder] = marker

    # Line breaks in scraped reviews arrive as HTML tags
    text = HTML_BREAK.sub(" ", text)

    words = []
    for token in _tokenizer()(text):
        lower_token = token.lower()

        if lower_token in placeholders:
            words.append(placeholders[lower_token])
        elif not (remove_punctuation and is_punctuation(token)) and lower_token not in stop_words:
            words.append(lower_token)

    return words


def clean_texts(texts: Iterable[str], **kwargs) -> list[list[str]]:
    """Run ``clean_text`` on every text in ``texts`` and return the lists of words."""
    return [clean_text(text, **kwargs) for text in texts]
