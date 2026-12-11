"""Moving-average and exponential smoothers. A series goes in, a series comes out.

A smoother irons out the ups and downs of a series. The smoothed value at period
``t`` is the forecast for period ``t + 1``. So:

* ``one_step_forecasts(smoothed)`` shifts it one period, so each forecast lines up
  with the value it predicts. The first forecast is blank;
* ``smoothed.iloc[-1]`` is the forecast for the next, unseen period.
  ``flat_forecast`` repeats it into the future. These methods have no trend, so
  every future period gets the same value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _as_series(series) -> pd.Series:
    return series.astype(float) if isinstance(series, pd.Series) else pd.Series(series, dtype=float)


def moving_average(series, n: int = 3) -> pd.Series:
    """Return the average of the last ``n`` values at each point. The first ``n - 1`` are NaN."""
    if n < 1:
        raise ValueError(f"n is {n}, but a moving average needs at least 1 value. Pass n >= 1.")
    series = _as_series(series)
    values = series.to_numpy()
    averages = np.full(len(values), np.nan)
    for t in range(n - 1, len(values)):
        averages[t] = values[t - n + 1 : t + 1].mean()
    return pd.Series(averages, index=series.index, name=series.name)


def exponential_smoothing(series, alpha: float) -> pd.Series:
    """Return the exponential smoothing: a running average that weights recent values most.

    ``s[0] = y[0]`` and ``s[t] = alpha * y[t] + (1 - alpha) * s[t - 1]``. A large
    ``alpha`` follows recent values closely. A small one averages over a long memory.
    """
    if not 0 < alpha <= 1:
        raise ValueError(
            f"alpha is {alpha}, outside the allowed range. Pass an alpha above 0 and at most 1."
        )
    series = _as_series(series)
    if series.empty:
        return series
    values = series.to_numpy()
    smoothed = np.empty(len(values))
    smoothed[0] = values[0]
    for t in range(1, len(values)):
        smoothed[t] = alpha * values[t] + (1 - alpha) * smoothed[t - 1]
    return pd.Series(smoothed, index=series.index, name=series.name)


def one_step_forecasts(smoothed: pd.Series) -> pd.Series:
    """Return the smoothed series shifted one period, to line up with the periods it forecasts."""
    return smoothed.shift(1)


def flat_forecast(smoothed: pd.Series, index) -> pd.Series:
    """Return the last smoothed value repeated for each future period in ``index``."""

    return pd.Series(float(smoothed.iloc[-1]), index=index, name=smoothed.name)
