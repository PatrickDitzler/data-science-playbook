"""Forecast error scores, written out by hand.

Each function takes the real values and the forecasts, as arrays or pandas Series.
It skips any position where either is missing. So you can score a smoother whose
first forecasts are blank without trimming it first.

Values are paired by position. Two Series must carry the same index, so a forecast
for other periods cannot be scored by mistake.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _paired(actual, forecast) -> tuple[np.ndarray, np.ndarray]:
    if (
        isinstance(actual, pd.Series)
        and isinstance(forecast, pd.Series)
        and len(actual) == len(forecast)
        and not actual.index.equals(forecast.index)
    ):
        raise ValueError(
            "The actual values and the forecasts are labeled with different periods, so "
            "pairing them by position could score the wrong periods against each other. "
            "Select the same periods in both, or pass .to_numpy() on both to pair by position."
        )
    actual = np.asarray(actual, dtype=float)
    forecast = np.asarray(forecast, dtype=float)
    if actual.shape != forecast.shape:
        raise ValueError(
            f"The actual values have shape {actual.shape} and the forecasts {forecast.shape}, "
            "so they cannot be paired. Pass one forecast for each actual value."
        )
    keep = ~(np.isnan(actual) | np.isnan(forecast))
    if not keep.any():
        raise ValueError(
            "No position has both an actual value and a forecast, so there is nothing to "
            "score. Check that the forecasts cover the same periods as the actual values."
        )
    return actual[keep], forecast[keep]


def mae(actual, forecast) -> float:
    """Return the mean absolute error (MAE): the average size of a miss."""
    actual, forecast = _paired(actual, forecast)
    return float(np.mean(np.abs(actual - forecast)))


def mse(actual, forecast) -> float:
    """Return the mean squared error (MSE): the average squared miss, so big misses count more."""
    actual, forecast = _paired(actual, forecast)
    return float(np.mean((actual - forecast) ** 2))


def rmse(actual, forecast) -> float:
    """Return the root mean squared error (RMSE): a typical miss, in the units of the series."""
    return float(np.sqrt(mse(actual, forecast)))


def mape(actual, forecast) -> float:
    """Return the mean absolute percentage error (MAPE): the average miss in percent.

    It returns NaN when any actual value is 0, because a percentage of 0 is undefined.
    MAE and RMSE still work on such a series.
    """
    actual, forecast = _paired(actual, forecast)
    if np.any(actual == 0):
        return float("nan")
    return float(np.mean(np.abs((actual - forecast) / actual)) * 100)


def accuracy_table(actual, forecasts: dict) -> pd.DataFrame:
    """Return a table of MAE, MSE, RMSE, and MAPE, one row per named forecast."""

    rows = {
        name: {"MAE": mae(actual, forecast), "MSE": mse(actual, forecast),
               "RMSE": rmse(actual, forecast), "MAPE %": mape(actual, forecast)}
        for name, forecast in forecasts.items()
    }  # fmt: skip
    return pd.DataFrame(rows).T
