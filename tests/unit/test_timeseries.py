from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from sklearn.metrics import (
    mean_absolute_error,
    mean_absolute_percentage_error,
    mean_squared_error,
    root_mean_squared_error,
)

from dskit.data import synthetic
from dskit.eda.plots import forecast_comparison_plot
from dskit.timeseries import errors, smoothing, trend


@pytest.fixture
def passengers():
    frame = synthetic.make("air_passengers", n=144)
    return frame.set_index("month")["passengers"]


@pytest.fixture
def yearly():
    """A short made-up yearly series with a gentle downward trend."""
    rng = np.random.default_rng(42)
    year = np.arange(2004, 2019)
    value = 400 - 2.5 * (year - 2004) + rng.normal(0, 15, len(year))
    return pd.Series(value.round(2), index=pd.Index(year, name="year"), name="value")


def test_errors_match_sklearn():
    rng = np.random.default_rng(0)
    y, predicted = rng.uniform(50, 150, 40), rng.uniform(50, 150, 40)
    assert np.isclose(errors.mae(y, predicted), mean_absolute_error(y, predicted))
    assert np.isclose(errors.mse(y, predicted), mean_squared_error(y, predicted))
    assert np.isclose(errors.rmse(y, predicted), root_mean_squared_error(y, predicted))
    expected_mape = 100 * mean_absolute_percentage_error(y, predicted)
    assert np.isclose(errors.mape(y, predicted), expected_mape)


def test_errors_skip_missing_and_validate():
    y = pd.Series([10.0, 20.0, 30.0, 40.0])
    predicted = pd.Series([np.nan, 22.0, 27.0, 40.0])
    assert np.isclose(errors.mae(y, predicted), 5 / 3)
    assert np.isnan(errors.mape([0.0, 1.0], [1.0, 1.0]))
    with pytest.raises(ValueError):
        errors.mae([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        errors.mae([np.nan], [1.0])

    table = errors.accuracy_table(y, {"a": predicted, "b": y})
    assert list(table.columns) == ["MAE", "MSE", "RMSE", "MAPE %"]
    assert table.loc["b"].sum() == 0


def test_moving_average_matches_rolling(yearly):
    sma = smoothing.moving_average(yearly, n=3)
    assert np.allclose(sma, yearly.rolling(3).mean(), equal_nan=True)
    assert sma.index.equals(yearly.index)
    assert sma.isna().sum() == 2
    with pytest.raises(ValueError):
        smoothing.moving_average(yearly, n=0)


@pytest.mark.parametrize("alpha", [0.2, 0.8, 1.0])
def test_exponential_smoothing_matches_pandas_ewm(yearly, alpha):
    ses = smoothing.exponential_smoothing(yearly, alpha)
    assert np.allclose(ses, yearly.ewm(alpha=alpha, adjust=False).mean())
    with pytest.raises(ValueError):
        smoothing.exponential_smoothing(yearly, 0)


def test_one_step_and_flat_forecasts(yearly):
    ses = smoothing.exponential_smoothing([1.0, 2.0, 3.0], 0.5)
    shifted = smoothing.one_step_forecasts(ses)
    assert np.isnan(shifted.iloc[0]) and shifted.iloc[1] == ses.iloc[0]
    future = trend.future_index(yearly.index, 3)
    flat = smoothing.flat_forecast(smoothing.moving_average(yearly), future)
    assert list(flat.index) == [2019, 2020, 2021]
    assert flat.nunique() == 1


def test_linear_and_quadratic_trend_match_formula(yearly):
    frame = pd.DataFrame({"y": yearly.to_numpy(), "Time": np.arange(1, len(yearly) + 1)})
    linear = trend.fit_trend(yearly, "linear")
    reference = smf.ols("y ~ Time", data=frame).fit()
    assert np.allclose(linear.params.to_numpy(), reference.params.to_numpy())
    assert np.allclose(linear.fitted, reference.fittedvalues)

    quadratic = trend.fit_trend(yearly, "quadratic")
    assert list(quadratic.params.index) == ["const", "Time", "Time_squared"]
    b0, b1, b2 = quadratic.params
    forecast = quadratic.forecast(2)
    assert np.allclose(forecast, [b0 + b1 * t + b2 * t**2 for t in (16, 17)])
    assert list(forecast.index) == [2019, 2020]
    with pytest.raises(ValueError):
        trend.fit_trend(yearly, "cubic")


def test_seasonal_trend(passengers):
    model = trend.fit_trend(passengers, "seasonal", period=12)
    means = trend.seasonal_means(passengers, 12)
    assert model.reference_label == means.idxmax()
    assert model.reference_label not in model.params.index
    assert len(model.params) == 2 + 11
    forecast = model.forecast(13)
    assert forecast.index[0] == pd.Timestamp("1961-01-01")
    # same calendar month one year apart differs only by 12 trend steps
    assert np.isclose(forecast.iloc[12] - forecast.iloc[0], 12 * model.params["Time"])
    fixed = trend.fit_trend(passengers, "seasonal", period=12, reference=1)
    assert "Jan" not in fixed.params.index
    with pytest.raises(ValueError):
        trend.fit_trend(passengers, "seasonal")


def test_seasons_without_dates():
    series = pd.Series([10.0, 20, 30, 40, 11, 21, 31, 41, 12, 22, 32, 42])
    assert list(trend.season_positions(series.index, 4)[:5]) == [1, 2, 3, 4, 1]
    model = trend.fit_trend(series, "seasonal", period=4)
    assert model.reference_label == "Q4"
    assert np.allclose(model.forecast(4).to_numpy(), [13, 23, 33, 43], atol=1e-6)
    assert trend.season_labels(3) == ["S1", "S2", "S3"]
    with pytest.raises(ValueError):
        trend.trend_design(np.arange(3), "seasonal")


def test_forecast_comparison_plot(passengers):
    train, test = passengers.iloc[:-12], passengers.iloc[-12:]
    model = trend.fit_trend(train, "linear")
    ax = forecast_comparison_plot(
        passengers, {"linear": model.forecast(12)}, split_at=test.index[0]
    )
    assert len(ax.get_lines()) == 3
    plt.close("all")
