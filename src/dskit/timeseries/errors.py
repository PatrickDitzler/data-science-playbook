"""Forecast error scores, written out by hand.

Each function takes the real values and the forecasts, as arrays or pandas Series.
It skips any position where either is missing. So you can score a smoother whose
first forecasts are blank without trimming it first.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _paired(actual, pred) -> tuple[np.ndarray, np.ndarray]:
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    if actual.shape != pred.shape:
        raise ValueError(
            f"The actual values have shape {actual.shape} and the forecasts {pred.shape}, "
            "so they cannot be paired. Pass one forecast for each actual value."
        )
    keep = ~(np.isnan(actual) | np.isnan(pred))
    if not keep.any():
        raise ValueError(
            "No position has both an actual value and a forecast, so there is nothing to "
            "score. Check that the forecasts cover the same periods as the actual values."
        )
    return actual[keep], pred[keep]


def mae(actual, pred) -> float:
    """Return the mean absolute error (MAE): the average size of a miss."""
    actual, pred = _paired(actual, pred)
    return float(np.mean(np.abs(actual - pred)))


def mse(actual, pred) -> float:
    """Return the mean squared error (MSE): the average squared miss, so big misses count more."""
    actual, pred = _paired(actual, pred)
    return float(np.mean((actual - pred) ** 2))


def rmse(actual, pred) -> float:
    """Return the root mean squared error (RMSE): a typical miss, in the units of the series."""
    return float(np.sqrt(mse(actual, pred)))


def mape(actual, pred) -> float:
    """Return the mean absolute percentage error (MAPE): the average miss in percent.

    It returns NaN when any actual value is 0, because a percentage of 0 is undefined.
    MAE and RMSE still work on such a series.
    """
    actual, pred = _paired(actual, pred)
    if np.any(actual == 0):
        return float("nan")
    return float(np.mean(np.abs((actual - pred) / actual)) * 100)


def accuracy_table(actual, forecasts: dict) -> pd.DataFrame:
    """Return a table of MAE, MSE, RMSE, and MAPE, one row per named forecast."""

    rows = {
        name: {"MAE": mae(actual, pred), "MSE": mse(actual, pred),
               "RMSE": rmse(actual, pred), "MAPE %": mape(actual, pred)}
        for name, pred in forecasts.items()
    }  # fmt: skip
    return pd.DataFrame(rows).T
