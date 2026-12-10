"""Fit a trend line through time, with or without a seasonal pattern.

A series goes in, a series comes out. ``fit_trend(series, kind=...)`` numbers the
periods ``Time = 1, 2, ..., n`` and fits a least squares regression with statsmodels.
It returns a ``TrendModel``. Its ``fitted`` values line up with the series, and
``forecast(steps)`` carries the trend and seasons into the future.

Kinds:

* ``"linear"``: ``y ~ Time``, a straight line
* ``"quadratic"``: ``y ~ Time + Time_squared`` (``Time_squared = Time ** 2``), for growth that speeds up
* ``"seasonal"``: ``y ~ Time`` plus a 0/1 column for each season except one reference
  season. Each season's coefficient is its average gap from the reference season,
  with the trend held fixed. By default the reference is the season with the highest
  average, so each coefficient reads as "how far below the peak season".
"""

from __future__ import annotations

import calendar
from dataclasses import dataclass

import numpy as np
import pandas as pd
import statsmodels.api as sm

KINDS = ("linear", "quadratic", "seasonal")


def season_labels(period: int) -> list[str]:
    """Return names for seasons 1 to period: Q1-Q4, Jan-Dec, or else S1, S2, and so on."""
    if period == 4:
        return [f"Q{quarter}" for quarter in range(1, 5)]
    if period == 12:
        return list(calendar.month_abbr)[1:]
    return [f"S{season}" for season in range(1, period + 1)]


def season_positions(index, period: int) -> np.ndarray:
    """Return which season (1 to period) each entry of ``index`` falls in.

    Monthly or quarterly dates use the calendar month or quarter. Anything else counts
    from the first value.
    """
    if isinstance(index, pd.DatetimeIndex) and period == 12:
        return index.month.to_numpy()
    if isinstance(index, pd.DatetimeIndex) and period == 4:
        return index.quarter.to_numpy()
    return np.arange(len(index)) % period + 1


def seasonal_means(series: pd.Series, period: int) -> pd.Series:
    """Return the average of the series in each season, labeled by season name."""
    positions = season_positions(series.index, period)
    means = series.groupby(positions).mean()
    means.index = [season_labels(period)[position - 1] for position in means.index]
    return means


def future_index(index, steps: int) -> pd.Index:
    """Return the next ``steps`` periods after ``index``.

    Dates continue at the same frequency. Numbers continue at the last step size.
    """
    if isinstance(index, pd.DatetimeIndex):
        freq = index.freq or pd.DatetimeIndex(index, freq="infer").freq
        if freq is None:
            raise ValueError(
                "The dates have no set frequency and none can be inferred, so the next "
                "dates are unknown. Set freq on the index first."
            )
        return pd.date_range(index[-1], periods=steps + 1, freq=freq)[1:]
    values = np.asarray(index)
    step = values[-1] - values[-2] if len(values) > 1 else 1
    return pd.Index(values[-1] + step * np.arange(1, steps + 1), name=index.name)


def trend_design(
    time: np.ndarray,
    kind: str,
    *,
    seasons: np.ndarray | None = None,
    period: int | None = None,
    reference: int | None = None,
) -> pd.DataFrame:
    """Return the input columns (with a constant) for one of the three trend regressions."""
    if kind not in KINDS:
        raise ValueError(f"kind is {kind!r}, which is not a trend this fits. Use one of {KINDS}.")
    X = pd.DataFrame({"const": 1.0, "Time": np.asarray(time, dtype=float)})
    if kind == "quadratic":
        X["Time_squared"] = X["Time"] ** 2
    if kind == "seasonal":
        if seasons is None or period is None or reference is None:
            raise ValueError(
                "A seasonal trend needs seasons, period, and reference, and one is missing. "
                "Pass all three."
            )
        labels = season_labels(period)
        for position in range(1, period + 1):
            if position != reference:
                X[labels[position - 1]] = (np.asarray(seasons) == position).astype(float)
    return X


@dataclass
class TrendModel:
    """A fitted trend regression. See the module docstring."""

    kind: str
    results: object  # statsmodels RegressionResultsWrapper
    index: pd.Index
    name: str | None = None
    period: int | None = None
    reference: int | None = None

    @property
    def params(self) -> pd.Series:
        """Return the fitted coefficients."""
        return self.results.params

    @property
    def fitted(self) -> pd.Series:
        """Return the fitted values, lined up with the series."""
        return pd.Series(np.asarray(self.results.fittedvalues), index=self.index, name=self.name)

    @property
    def reference_label(self) -> str | None:
        """Return the name of the reference season, or None for a trend with no seasons."""
        return None if self.reference is None else season_labels(self.period)[self.reference - 1]

    def forecast(self, steps: int) -> pd.Series:
        """Return forecasts for the next ``steps`` periods, indexed like the series."""
        n = len(self.index)
        time = np.arange(n + 1, n + steps + 1)
        index = future_index(self.index, steps)
        seasons = None
        if self.kind == "seasonal":
            if isinstance(index, pd.DatetimeIndex):
                seasons = season_positions(index, self.period)
            else:
                seasons = (time - 1) % self.period + 1
        X = trend_design(time, self.kind, seasons=seasons, period=self.period,
                         reference=self.reference)  # fmt: skip
        return pd.Series(np.asarray(self.results.predict(X)), index=index, name=self.name)


def fit_trend(
    series: pd.Series,
    kind: str = "linear",
    *,
    period: int | None = None,
    reference: int | str = "highest",
) -> TrendModel:
    """Fit a linear, quadratic, or seasonal trend to ``series``.

    For ``kind="seasonal"``, pass ``period`` (4 for quarters, 12 for months). You can
    also pass ``reference``: a season number (1 to period), or ``"highest"`` (default)
    for the season with the largest average.
    """
    series = series.astype(float)
    time = np.arange(1, len(series) + 1)
    seasons = reference_season = None
    if kind == "seasonal":
        if not period or period < 2:
            raise ValueError(
                f"period is {period}, but a seasonal trend needs at least 2 seasons. "
                "Pass period=4 for quarters or period=12 for months."
            )

        seasons = season_positions(series.index, period)
        if reference == "highest":
            reference_season = int(series.groupby(seasons).mean().idxmax())
        else:
            reference_season = int(reference)
    X = trend_design(time, kind, seasons=seasons, period=period, reference=reference_season)
    results = sm.OLS(series.to_numpy(), X).fit()
    return TrendModel(
        kind=kind,
        results=results,
        index=series.index,
        name=series.name,
        period=period if kind == "seasonal" else None,
        reference=reference_season,
    )
