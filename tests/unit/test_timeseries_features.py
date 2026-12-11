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


def test_seasonal_naive_is_not_a_feature_when_a_lag_already_holds_it(monthly):
    seen = []

    class Recorder(LinearRegression):
        def fit(self, X, y):
            seen.append(list(X.columns))
            return super().fit(X, y)

    features.backtest(monthly, Recorder, horizon=12, period=12, n_lags=2, n_origins=1)
    assert seen[-1] == ["lag_12", "lag_13", "month"]
    # With no lag one season back, the seasonal naive value stays a feature.
    features.backtest(monthly, Recorder, horizon=3, period=12, n_lags=2, n_origins=1)
    assert seen[-1] == ["lag_3", "lag_4", "month", "seasonal_naive"]


def test_backtest_shows_seasonal_naive_plus_drift(monthly):
    scores, forecasts = features.backtest(
        monthly, LinearRegression, horizon=6, period=12, n_lags=3, n_origins=3
    )
    assert list(scores.columns) == ["model", "seasonal naive", "seasonal naive + drift", "naive"]
    # The series rises 24 every year, so adding the average yearly change closes the gap.
    assert np.allclose(scores["seasonal naive + drift"], 0)
    gap = forecasts["seasonal naive + drift"] - forecasts["seasonal naive"]
    assert np.allclose(gap, 24)


def test_backtest_keeps_overlapping_forecasts_in_origin_order(monthly):
    _, forecasts = features.backtest(
        monthly, LinearRegression, horizon=12, period=12, n_lags=12, n_origins=3, step=6
    )
    assert forecasts.index.is_monotonic_increasing
    assert forecasts.index.duplicated().any()
    for _, origins in forecasts.groupby(level=0)["origin"]:
        assert origins.is_monotonic_increasing


def test_forecast_ahead_says_when_nothing_is_left_to_train_on(monthly):
    with pytest.raises(ValueError, match="none is left to train on"):
        features.forecast_ahead(
            monthly.iloc[:12], LinearRegression(), horizon=12, period=12, n_lags=12
        )


def test_forecast_ahead_works_on_a_numbered_series(monthly):
    numbered = monthly.reset_index(drop=True)
    ahead = features.forecast_ahead(
        numbered, LinearRegression(), horizon=6, period=12, n_lags=3, calendar=()
    )
    assert list(ahead.index) == list(range(72, 78))
    with pytest.raises(ValueError, match="need dates"):
        features.forecast_ahead(numbered, LinearRegression(), horizon=6, period=12, n_lags=3)
