from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

from dskit.timeseries import features


@pytest.fixture
def monthly():
    """Six years of a rising series with a repeating 12-month pattern."""
    months = pd.date_range("2000-01-01", periods=72, freq="MS")
    step = np.arange(72)
    return pd.Series(100 + 2 * step + 10 * np.sin(2 * np.pi * step / 12), index=months)


def test_feature_table_lags_and_target(monthly):
    table = features.feature_table(monthly, horizon=3, period=12, n_lags=2, calendar=("month",))
    assert list(table.columns) == ["lag_3", "lag_4", "month", "seasonal_naive", "target"]
    assert table["lag_3"].iloc[5] == monthly.iloc[2]
    assert table["target"].iloc[20] == pytest.approx(monthly.iloc[20] - monthly.iloc[8])
    assert table["month"].iloc[0] == 1


def test_feature_table_guards(monthly):
    with pytest.raises(ValueError, match="no longer than one season"):
        features.feature_table(monthly, horizon=13, period=12, n_lags=2)
    with pytest.raises(KeyError, match="Unknown calendar"):
        features.feature_table(monthly, horizon=3, period=12, n_lags=2, calendar=("week",))


def test_a_model_that_learns_nothing_is_the_seasonal_naive(monthly):
    scores, forecasts = features.backtest(
        monthly, lambda: DummyRegressor(strategy="constant", constant=0.0),
        horizon=6, period=12, n_lags=3, n_origins=3,
    )  # fmt: skip
    assert len(scores) == 3 and len(forecasts) == 18
    assert np.allclose(scores["model"], scores["seasonal naive"])
    assert scores.index.is_monotonic_increasing


def test_a_linear_model_learns_the_steady_rise(monthly):
    scores, _ = features.backtest(
        monthly, LinearRegression, horizon=6, period=12, n_lags=3, n_origins=3
    )
    # The series rises 24 a year, so the seasonal naive is always 24 too low.
    assert np.allclose(scores["seasonal naive"], 24)
    assert (scores["model"] < 1).all()


def test_backtest_needs_enough_history(monthly):
    with pytest.raises(ValueError, match="too few periods"):
        features.backtest(monthly, LinearRegression, horizon=6, period=12, n_lags=3, n_origins=12)


def test_forecast_ahead_continues_the_dates(monthly):
    ahead = features.forecast_ahead(monthly, LinearRegression(), horizon=6, period=12, n_lags=3)
    assert len(ahead) == 6 and ahead.index[0] == pd.Timestamp("2006-01-01")
    step = np.arange(72, 78)
    expected = 100 + 2 * step + 10 * np.sin(2 * np.pi * step / 12)
    assert np.allclose(ahead.to_numpy(), expected, atol=1)
