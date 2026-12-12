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


def test_period_checks_reject_ambiguous_dates_and_skipped_months():
    dates = ["2024-01", "2024-02", "2024-04"]
    with pytest.raises(ValueError, match="numbered periods"):
        trend.check_periods(pd.Series([1, 2, 3], index=dates))
    with pytest.raises(ValueError, match="not evenly spaced"):
        trend.check_periods(pd.Series([1, 2, 3], index=pd.PeriodIndex(dates, freq="M")))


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


def test_errors_refuse_series_labeled_with_different_periods():
    actual = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2020-01-01", periods=3, freq="MS"))
    shifted = pd.Series([1.0, 2.0, 3.0], index=pd.date_range("2025-01-01", periods=3, freq="MS"))
    with pytest.raises(ValueError, match="different periods"):
        errors.mae(actual, shifted)
    with pytest.raises(ValueError, match="to_numpy"):
        errors.accuracy_table(actual, {"shifted": shifted})
    # Pairing by position stays possible, but only when asked for.
    assert errors.mae(actual.to_numpy(), shifted.to_numpy()) == 0
    assert errors.mae(actual, shifted.to_numpy()) == 0


def test_seasonal_forecast_keeps_counting_seasons_for_other_periods():
    # 100 days from a Monday, with a peak every Monday. Training ends on a Tuesday.
    days = pd.date_range("2024-01-01", periods=100, freq="D")
    series = pd.Series(np.where(days.day_of_week == 0, 100.0, 10.0), index=days)
    forecast = trend.fit_trend(series, "seasonal", period=7).forecast(14)
    assert np.allclose(forecast[forecast.index.day_of_week == 0], 100)
    assert np.allclose(forecast[forecast.index.day_of_week != 0], 10)


def test_fit_trend_checks_the_reference_season_and_missing_values(passengers):
    for reference in (0, 13):
        with pytest.raises(ValueError, match="numbered 1 to 12"):
            trend.fit_trend(passengers, "seasonal", period=12, reference=reference)
    assert trend.fit_trend(passengers, "seasonal", period=12, reference=12).reference_label == "Dec"
    with pytest.raises(ValueError, match="1 missing value"):
        trend.fit_trend(pd.Series([1.0, np.nan, 3.0, 4.0]))


def test_exponential_smoothing_of_an_empty_series_is_empty():
    assert smoothing.exponential_smoothing(pd.Series([], dtype=float), 0.3).empty


def test_check_periods_names_what_is_wrong_with_the_periods(passengers):
    trend.check_periods(passengers)
    trend.check_periods(pd.Series([1.0, 2.0, 3.0], index=[1950, 1951, 1952]))
    twice = pd.concat([passengers, passengers.iloc[[5]]]).sort_index()
    with pytest.raises(ValueError, match=r"1 period\(s\) appear more than once"):
        trend.check_periods(twice)
    with pytest.raises(ValueError, match="more than once"):
        trend.check_periods(twice, need_every_period=False)
    with pytest.raises(ValueError, match="not evenly spaced"):
        trend.check_periods(passengers.drop(passengers.index[5]))
    with pytest.raises(ValueError, match="not evenly spaced"):
        trend.check_periods(pd.Series([1.0, 2.0, 3.0], index=[1950, 1951, 1953]))
    gap = passengers.astype(float).copy()
    gap.iloc[5] = np.nan
    with pytest.raises(ValueError, match=r"1 value\(s\) are missing"):
        trend.check_periods(gap)
    # Callers inspecting gaps can still check just the order and uniqueness.
    trend.check_periods(gap, need_every_period=False)
    trend.check_periods(passengers.drop(passengers.index[5]), need_every_period=False)


def test_dates_must_match_the_requested_frequency(passengers):
    trend.check_periods(passengers, freq="MS")
    with pytest.raises(ValueError, match="FREQ"):
        trend.check_periods(passengers, freq="QS")
    with pytest.raises(ValueError, match="FREQ"):
        trend.check_periods(passengers.shift(1, freq="D"), freq="MS")
    with pytest.raises(ValueError, match="FREQ"):
        trend.check_periods(passengers.drop(passengers.index[3]), freq="MS")


def test_history_must_run_forward_and_have_finite_values(yearly):
    with pytest.raises(ValueError, match="earliest"):
        trend.fit_trend(yearly[::-1])
    with pytest.raises(ValueError, match="earliest"):
        trend.future_index(yearly.index[::-1], 1)
    with pytest.raises(ValueError, match="positive whole number"):
        trend.future_index(yearly.index, 0)
    with pytest.raises(ValueError, match="missing periods"):
        trend.check_periods(pd.Series([1.0, 2.0], index=[2001, np.nan]))
    with pytest.raises(ValueError, match="infinity"):
        trend.check_periods(pd.Series([1.0, np.inf]))
