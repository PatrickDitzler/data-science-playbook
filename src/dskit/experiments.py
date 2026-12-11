"""Keep a log of tries on one problem, and see how far the best try's score flatters it.

* :class:`ExperimentLog`: one row per try: what changed, the validation score, and the time.
* :func:`best_of_many`: how much the best of many validation scores beats the true score,
  when every try is equally good. That gap is the optimism you take on by choosing.

A try is one run of one setting, scored on validation data. Choose on validation data, then
score the chosen try on the test data once.
"""

from __future__ import annotations

import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pandas as pd

from dskit import settings


class ExperimentLog:
    """A table of tries: each has a name, what changed, a validation score, and seconds.

    ``higher_is_better`` says which way the score points, so :meth:`best` picks right.
    """

    def __init__(self, metric: str, higher_is_better: bool = True):
        self.metric = metric
        self.higher_is_better = higher_is_better
        self.rows: list[dict] = []

    def add(self, name: str, change: str, score: float, seconds: float = float("nan"), **notes):
        """Record one try. ``notes`` are extra columns, such as a train score or settings."""
        self._check_new(name)
        self.rows.append({"try": name, "change": change, self.metric: float(score),
                          "seconds": float(seconds), **notes})  # fmt: skip
        return self

    def _check_new(self, name: str) -> None:
        if any(row["try"] == name for row in self.rows):
            raise ValueError(
                f"a try named {name!r} is already in the log; give each try its own name"
            )

    @contextmanager
    def timed(self, name: str, change: str, **notes):
        """Time a block and record it: ``with log.timed("2", "add text") as result: result["score"] = ...``."""
        # Check the name first, so a repeated name fails before the block does its work
        self._check_new(name)
        result: dict = {}
        start = time.perf_counter()
        yield result
        if "score" not in result:
            raise KeyError("set result['score'] inside the with block, so the try has a score")
        score = result.pop("score")
        self.add(name, change, score, time.perf_counter() - start, **notes, **result)

    def table(self) -> pd.DataFrame:
        """The log as a table, one row per try, in the order they ran."""
        if not self.rows:
            return pd.DataFrame(columns=["change", self.metric, "seconds"])
        return pd.DataFrame(self.rows).set_index("try")

    def best(self) -> pd.Series:
        """The try with the best validation score. Ties go to the earlier, simpler try.

        A try whose score is missing (NaN) is never the best.
        """
        table = self.table()
        if table.empty:
            raise ValueError("the log is empty; add a try first")
        scores = table[self.metric]
        if scores.isna().all():
            raise ValueError(
                f"every try has a missing {self.metric} score, so none can be the best; "
                "check how the scores were computed"
            )
        # nanargmax and nanargmin skip missing scores and keep the first on a tie
        values = scores.to_numpy(dtype=float)
        position = np.nanargmax(values) if self.higher_is_better else np.nanargmin(values)
        return table.iloc[position]

    def save(self, path: str | Path) -> Path:
        """Write the log to a CSV file and return its path."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.table().to_csv(path)
        return path


def best_of_many(
    true_score: float, n_validation: int, tries=(1, 2, 5, 10, 20, 50, 100), *, n_sims: int = 2000,
    seed: int = settings.SEED,
) -> pd.DataFrame:  # fmt: skip
    """How much the best validation accuracy beats the truth, when no try is really better.

    Every try has the same true accuracy ``true_score``. Each validation score is that
    accuracy measured on ``n_validation`` rows, so it wobbles by chance. Choosing the best
    of n tries picks the luckiest wobble. The table gives, for each n, the average best
    validation score and its gap over the truth.
    """
    if not 0 < true_score < 1:
        raise ValueError(f"true_score is {true_score}; pass an accuracy between 0 and 1")
    rng = np.random.default_rng(seed)
    most = max(tries)
    draws = rng.binomial(n_validation, true_score, size=(n_sims, most)) / n_validation
    rows = []
    for n in tries:
        best = draws[:, :n].max(axis=1)
        rows.append({"tries": n, "average best validation score": best.mean(),
                     "true score": true_score, "optimism": best.mean() - true_score})  # fmt: skip
    return pd.DataFrame(rows).set_index("tries")
