"""Mark which passages state a problem, a request, or a decision.

Part of the feedback context experiment, a work in progress: the markers, their scores,
and the names here may change without notice.

A marker gives each passage a score from 0 to 1 for "this passage says something worth
tagging". Two markers exist so far:

* :func:`rule_scores`, a few cue phrases, as the baseline. Like the cleaning rules, the
  cues were written by reading the invented exports, so they fit these formats only.
* :class:`TfidfMarker`, a small TF-IDF and logistic regression classifier. It is trained
  on labeled passages handed to it; it never reads the truth itself.

A later channel, such as a hosted decisions model or a chat model, would do the same job:
take passage texts and return one score per passage, with a name and a version, so its
scores sit in the store next to these and are measured the same way. None is built yet.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.pipeline import make_pipeline

RULES_NAME, RULES_VERSION = "cue rules", "1"
MODEL_NAME, MODEL_VERSION = "tf-idf logistic", "1"

CUES = {
    "problem": re.compile(
        r"\b(can ?not|can't|doesn't|does not|don't|won't|isn't|is not|not working|fails?"
        r"|failed|error|broken|bug|crash\w*|freez\w*|lost|loses?|drops?|wrong|missing"
        r"|slow\w*|stuck|down|late|every time|since the last update|for some reason"
        r"|is it normal|keeps? \w+ing|no longer|stopped)\b",
        re.IGNORECASE,
    ),
    "request": re.compile(
        r"\b(please|could you|can you|would (be|love|like|help|pay)|wish|feature idea"
        r"|any plan|let us|we need|it would really help|we'd like|add an? |support for)\b",
        re.IGNORECASE,
    ),
    "decision": re.compile(
        r"\b(we decided|we chose|we('re| are| will be) (switching|moving|cancel\w*|leaving)"
        r"|going with|we will (switch|move|cancel|renew)|signed|not renew\w*)\b",
        re.IGNORECASE,
    ),
}


def cue_kinds(text: str) -> list[str]:
    """Return the kinds of cue found in ``text``: problem, request, or decision."""
    return [kind for kind, pattern in CUES.items() if pattern.search(text)]


def rule_scores(texts: Sequence[str]) -> np.ndarray:
    """Return 1 for each text with any cue, else 0: the rules baseline."""
    return np.array([1.0 if cue_kinds(text) else 0.0 for text in texts])


class TfidfMarker:
    """A TF-IDF and logistic regression marker, tuned by cross-validation.

    ``fit`` takes texts, their labels, and a group per text (the document id), so
    passages of one document never sit on both sides of a fold.
    """

    name, version = MODEL_NAME, MODEL_VERSION

    def __init__(
        self,
        seed: int = 42,
        folds: int = 5,
        grid: Sequence[float] = (0.3, 1, 3, 10, 30, 100, 300, 1000),
    ):
        self.seed, self.folds, self.grid = seed, folds, list(grid)
        self.search: GridSearchCV | None = None

    def fit(self, texts: Sequence[str], labels: Sequence[int], groups: Sequence[str]):
        pipeline = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True),
            LogisticRegression(class_weight="balanced", max_iter=2000),
        )
        folds = min(self.folds, len(set(groups)))
        self.search = GridSearchCV(
            pipeline,
            {"logisticregression__C": self.grid},
            scoring="f1",
            cv=GroupKFold(n_splits=folds),
        )
        self.search.fit(list(texts), np.asarray(labels), groups=list(groups))
        return self

    @property
    def best_c(self) -> float:
        return self.search.best_params_["logisticregression__C"]

    @property
    def cv_f1(self) -> float:
        return float(self.search.best_score_)

    def scores(self, texts: Sequence[str]) -> np.ndarray:
        """Return the chance, from 0 to 1, that each text states something."""
        return self.search.predict_proba(list(texts))[:, 1]
