"""Forecast with features: past values (lags) and the calendar, fed to any regression model.

Tree models can struggle to extend a rising trend. The model here learns the *change*
from the seasonal naive forecast (the value one season back). Predicting zero change
gives the seasonal naive forecast.

* :func:`feature_table`: one row per period: lags, calendar columns, and the target.
* :func:`backtest`: forecast from several start points (origins) and score each one.
* :func:`forecast_ahead`: train on the whole series and forecast the next periods.

Every lag is at least ``horizon`` periods back, so each feature is known when the
forecast is made, for every step of the horizon.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pandas as pd

from dskit.timeseries.trend import check_counts, check_periods, future_index

CALENDAR = {
    "month": lambda index: index.month,
    "day_of_week": lambda index: index.day_of_week,
    "day_of_year": lambda index: index.day_of_year,
    "quarter": lambda index: index.quarter,
}


def feature_table(
    series: pd.Series, horizon: int, period: int, n_lags: int, calendar=("month",)
) -> pd.DataFrame:
    """Return the features, the seasonal naive forecast, and the target for every period.

    Lags run from ``horizon`` to ``horizon + n_lags - 1`` periods back. ``period`` (one
    season) must be at least ``horizon``, so the seasonal naive value is known too.
    """
    check_periods(series)
    return _lagged_table(series, horizon, period, n_lags, calendar)


def _lagged_table(series, horizon, period, n_lags, calendar):
    """Build the same columns for historical rows and future rows awaiting forecasts."""
    check_counts(horizon=horizon, period=period, n_lags=n_lags)
    if period < horizon:
        raise ValueError(
            f"period is {period} but horizon is {horizon}. The value one season back is "
            "unknown that far ahead, so use a horizon no longer than one season."
        )
    unknown = set(calendar) - set(CALENDAR)
    if unknown:
        raise KeyError(
            f"Unknown calendar columns {sorted(unknown)}; choose from {sorted(CALENDAR)}"
        )
    if calendar and not isinstance(series.index, pd.DatetimeIndex):
        raise ValueError(
            f"The calendar columns {list(calendar)} need dates. "
            "Pass calendar=() or index the series by date."
        )
    table = pd.DataFrame(index=series.index)
    for lag in range(horizon, horizon + n_lags):
        table[f"lag_{lag}"] = series.shift(lag)
    for name in calendar:
        table[name] = CALENDAR[name](series.index)
    table["seasonal_naive"] = series.shift(period)
    table["target"] = series - table["seasonal_naive"]
    return table


def _features(table: pd.DataFrame, period: int) -> list[str]:
    # When a lag sits exactly one season back, the seasonal naive column is a copy of it.
    skip = {"target"}
    if f"lag_{period}" in table.columns:
        skip.add("seasonal_naive")
    return [column for column in table.columns if column not in skip]


def _forecasts(history, train, ahead, model, features):
    """Fit the model and calculate all three baselines from the same history."""
    model.fit(train[features], train["target"])
    change = model.predict(ahead[features])
    if isinstance(change, pd.Series) and not change.index.equals(ahead.index):
        raise ValueError("Predictions cover different periods. Check the model's output index.")
    change = np.asarray(change, dtype=float)
    if change.shape != (len(ahead),) or not np.isfinite(change).all():
        raise ValueError(
            "The model must predict one finite change per period. Check for gaps or extra columns."
        )
    # Both the backtest and the future forecast estimate drift on complete training rows.
    seasonal = ahead["seasonal_naive"]
    return pd.DataFrame(
        {
            "model": seasonal + change,
            "seasonal naive": seasonal,
            "seasonal naive + drift": seasonal + train["target"].mean(),
            "naive": float(history.iloc[-1]),
        }
    )


def backtest(
    series: pd.Series,
    make_model: Callable,
    *,
    horizon: int,
    period: int,
    n_lags: int,
    n_origins: int,
    step: int | None = None,
    calendar=("month",),
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Forecast ``horizon`` periods ahead from ``n_origins`` start points, ``step`` apart.

    At each origin the model trains only on the periods before it. Returns the mean
    absolute error (MAE) per origin and every forecast made, for plots. Both tables hold
    the model and three baselines: the seasonal naive forecast, the same plus drift (the
    average change from one season to the next on rows with all lags), and the naive
    forecast (the last value).
    """
    step = horizon if step is None else step
    check_counts(n_origins=n_origins, step=step)
    table = feature_table(series, horizon, period, n_lags, calendar)
    features = _features(table, period)
    scores, forecasts = [], []
    for i in range(n_origins):
        end = len(series) - horizon - i * step
        if end <= max(period, horizon + n_lags - 1):
            raise ValueError(
                f"Origin {i + 1} leaves too few periods to train on. Use fewer origins, "
                "a smaller step, or fewer lags."
            )
        train = table.iloc[:end].dropna()
        test = table.iloc[end : end + horizon]
        forecast = _forecasts(series.iloc[:end], train, test, make_model(), features)
        forecast.insert(0, "actual", series.iloc[end : end + horizon])
        forecast.insert(0, "origin", series.index[end])
        forecasts.append(forecast)
        row = {"origin": series.index[end]}
        for name in ["model", "seasonal naive", "seasonal naive + drift", "naive"]:
            row[name] = float(np.mean(np.abs(forecast[name] - forecast["actual"])))
        scores.append(row)
    made = pd.concat(forecasts).rename_axis("period").reset_index()
    # Overlapping windows forecast one period more than once: keep those in origin order.
    made = made.sort_values(["period", "origin"]).set_index("period")
    made.index.name = series.index.name
    return pd.DataFrame(scores).set_index("origin").sort_index(), made


def forecast_ahead(
    series: pd.Series,
    model,
    *,
    horizon: int,
    period: int,
    n_lags: int,
    calendar=("month",),
    include_baselines: bool = False,
) -> pd.Series | pd.DataFrame:
    """Train on all available history and forecast the next ``horizon`` periods.

    Set ``include_baselines=True`` for a table with all four forecasts from the backtest.
    """
    check_periods(series)
    future = pd.Series(np.nan, index=future_index(series.index, horizon))
    extended = pd.concat([series.astype(float), future])
    table = _lagged_table(extended, horizon, period, n_lags, calendar)
    features = _features(table, period)
    known = table.iloc[: len(series)].dropna()
    if known.empty:
        raise ValueError(
            f"The series has {len(series)} periods, and none is left to train on once the "
            f"lags and the season of {period} periods are filled in. Use a longer series, "
            "fewer lags, or a shorter horizon."
        )
    ahead = table.iloc[len(series) :]
    forecasts = _forecasts(series, known, ahead, model, features)
    return forecasts if include_baselines else forecasts["model"].rename("forecast")
