"""Forecast with features: past values (lags) and the calendar, fed to any regression model.

Tree models such as gradient boosting cannot predict beyond the values they trained on,
so a rising series would beat them. So the model here learns the *change* from the
seasonal naive forecast (the value one season back), not the value itself. A model that
learns nothing then falls back to the seasonal naive forecast.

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

from dskit.timeseries.trend import future_index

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
    table = pd.DataFrame(index=series.index)
    for lag in range(horizon, horizon + n_lags):
        table[f"lag_{lag}"] = series.shift(lag)
    for name in calendar:
        table[name] = CALENDAR[name](series.index)
    table["seasonal_naive"] = series.shift(period)
    table["target"] = series - table["seasonal_naive"]
    return table


def _features(table: pd.DataFrame) -> list[str]:
    return [column for column in table.columns if column != "target"]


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
    absolute error (MAE) per origin for the model, the seasonal naive forecast, and the
    naive forecast (the last value), and every forecast made, for plots.
    """
    step = step or horizon
    table = feature_table(series, horizon, period, n_lags, calendar)
    features = _features(table)
    scores, forecasts = [], []
    for i in range(n_origins):
        end = len(series) - horizon - i * step
        if end <= n_lags + period:
            raise ValueError(
                f"Origin {i + 1} leaves too few periods to train on. Use fewer origins, "
                "a smaller step, or fewer lags."
            )
        train = table.iloc[:end].dropna()
        test = table.iloc[end : end + horizon]
        model = make_model().fit(train[features], train["target"])
        forecast = pd.DataFrame(
            {
                "origin": series.index[end],
                "actual": series.iloc[end : end + horizon],
                "model": test["seasonal_naive"] + model.predict(test[features]),
                "seasonal naive": test["seasonal_naive"],
                "naive": float(series.iloc[end - 1]),
            }
        )
        forecasts.append(forecast)
        row = {"origin": series.index[end]}
        for name in ["model", "seasonal naive", "naive"]:
            row[name] = float(np.mean(np.abs(forecast[name] - forecast["actual"])))
        scores.append(row)
    return pd.DataFrame(scores).set_index("origin").sort_index(), pd.concat(forecasts).sort_index()


def forecast_ahead(
    series: pd.Series, model, *, horizon: int, period: int, n_lags: int, calendar=("month",)
) -> pd.Series:
    """Train ``model`` on the whole series and forecast the next ``horizon`` periods."""
    future = pd.Series(np.nan, index=future_index(series.index, horizon))
    extended = pd.concat([series.astype(float), future])
    extended.index.freq = series.index.freq
    table = feature_table(extended, horizon, period, n_lags, calendar)
    features = _features(table)
    known = table.iloc[: len(series)].dropna()
    model.fit(known[features], known["target"])
    ahead = table.iloc[len(series) :]
    return (ahead["seasonal_naive"] + model.predict(ahead[features])).rename("forecast")
