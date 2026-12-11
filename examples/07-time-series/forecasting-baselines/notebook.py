# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Three simple forecasters and how to choose between them
#
# **Which forecast should you trust for the next number, and how do you tell?** An
# airline that guesses next year's passengers wrong ends up with too many planes or too
# few. Simple methods often do as well as complex ones, and anyone can check them.
#
# Before you reach for a more complex statistical model or a neural network, start with
# a baseline anyone can explain. A baseline is a simple method that any fancier one has
# to beat. There are three families:
#
# * average the last few values;
# * smooth the series, giving recent values more weight (exponential smoothing);
# * draw a regression line through time. It can be straight, curved, or have a bump
#   for each season.
#
# Each one has to beat the simplest forecast of all: **repeat the last value**. This is
# called the naive forecast. A method that cannot beat it adds nothing.
#
# This notebook builds all three on one airline series, seen two ways:
#
# * yearly totals: a short series of twelve values with steady growth;
# * the same data month by month: a long series with growth and a yearly pattern.
#
# Every method is scored twice. First in-sample: how well it tracks the data it was
# built from. Then on a **holdout**: the most recent periods, which it never saw. Only
# the second score tells you anything about forecasting.
#
# **Data:** monthly international airline passengers 1949-1960 in thousands, Box and
# Jenkins (R `datasets` package, public domain).
#

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import forecast_comparison_plot
from dskit.timeseries.errors import accuracy_table, mae, mape, mse, rmse
from dskit.timeseries.smoothing import (
    exponential_smoothing,
    flat_forecast,
    moving_average,
    one_step_forecasts,
)
from dskit.timeseries.trend import fit_trend, future_index, seasonal_means

pd.set_option("display.precision", 2)
print("FAST mode" if settings.FAST else "full data")

# %% [markdown]
# ## Yearly totals
#
# Add up the months of each year. That gives twelve yearly values. The task: a sensible
# figure for the next year.
#
# The plots and in-sample tables in each section use the whole series, to show how each
# method works. Every forecast scored on a holdout is refitted on earlier periods only.

# %%
passengers_df = load_dataset("air_passengers")
passengers_df["month"] = pd.to_datetime(passengers_df["month"])
passengers = passengers_df.set_index("month")["passengers"]
yearly = passengers.groupby(passengers.index.year).sum().rename("passengers")
yearly.index.name = "year"
yearly.to_frame().T

# %%
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(yearly.index, yearly.to_numpy(), marker="o")
ax.set_title("Airline passengers per year", fontsize=14, fontweight="bold")
ax.set_xlabel("Year")
ax.set_ylabel("Passengers (thousands)")
plt.show()

# %% [markdown]
# The totals climb almost every year, and the climb gets steeper. A forecast that only
# looks at recent levels will lag behind.
#
# ### Moving average and exponential smoothing
#
# A 3-year moving average forecasts next year as the average of the last three.
#
# Simple exponential smoothing uses every past value, but older values count for less.
# Each year back, a value's weight shrinks by a factor of `1 - alpha`. With
# `alpha = 0.3`, last year gets weight 0.3, the year before 0.3 x 0.7 = 0.21, then
# 0.147. So `alpha = 0.3` has a long memory, while `alpha = 0.7` reacts mostly to the
# latest year. For both, the last smoothed value is the forecast for the next year.
#
# To score a smoother in-sample, move each smoothed value one year forward. It then
# sits under the year it was a forecast for. Four error measures, all in the data's
# units except MAPE:
#
# * **MAE**, mean absolute error: the average size of a miss.
# * **MSE**, mean squared error: the average squared miss, which punishes big misses.
# * **RMSE**, the square root of MSE, back in thousands of passengers.
# * **MAPE**, mean absolute percentage error: the average miss as a percent of the
#   actual value.

# %%
# Line each smoother's output up with the year it predicts
yearly_in_sample = {
    "Naive (last value)": yearly.shift(1),
    "Moving average (n=3)": one_step_forecasts(moving_average(yearly, n=3)),
    "Exp. smoothing (alpha=0.3)": one_step_forecasts(exponential_smoothing(yearly, 0.3)),
    "Exp. smoothing (alpha=0.7)": one_step_forecasts(exponential_smoothing(yearly, 0.7)),
}

# The four measures, written out once for the moving average
moving_average_errors = {
    metric.__name__.upper(): metric(yearly, yearly_in_sample["Moving average (n=3)"])
    for metric in (mae, mse, rmse, mape)
}
rounded_errors = {name: round(value, 1) for name, value in moving_average_errors.items()}
print("3-year moving average, in-sample:", rounded_errors)

# %% [markdown]
# ### Regression on time
#
# Fit a straight-line trend (`passengers ~ Time`) and a curved (quadratic) trend
# (`passengers ~ Time + Time_squared`). `Time` numbers the years 1, 2, 3, ...
#
# R-squared is the share of the spread around the average that the line explains. 1
# means it passes through every point.
#
# The rows of the table do not cover the same years. A forecast with no value for a
# year is not scored on it: the naive forecast and the smoothers skip the first year,
# the moving average skips the first three, and the trend lines cover all twelve.

# %%
yearly_line = fit_trend(yearly, "linear")
yearly_curve = fit_trend(yearly, "quadratic")
print(f"Linear trend: {yearly_line.params['Time']:.1f} thousand more passengers per year, "
      f"R-squared {yearly_line.results.rsquared:.3f}")  # fmt: skip
yearly_in_sample |= {"Linear trend": yearly_line.fitted, "Quadratic trend": yearly_curve.fitted}
accuracy_table(yearly, yearly_in_sample)

# %% [markdown]
# In-sample numbers make the regressions look better than they are. A trend line is
# fitted to every year at once, including the year it is scored on. The smoothers only
# ever see the past. For a fair test, you need data that none of the methods has seen.
#
# ### Holdout: the last three years
#
# Rebuild every method on 1949 to 1957. Then ask each one for 1958, 1959, and 1960 in
# one go. The naive forecast and the smoothers have no trend. They give the same flat
# value for all three years. The regressions extend their line or curve.
#
# Three test years is very few. Treat small gaps in the table below as ties.

# %%
yearly_holdout = 3
yearly_train = yearly.iloc[:-yearly_holdout]
yearly_test = yearly.iloc[-yearly_holdout:]


def holdout_forecasts(train, test_index, *, n=3, alphas=(0.3, 0.7), trends=("linear",),
                      period=None):  # fmt: skip
    """Forecast ``test_index`` from ``train`` with every baseline method."""
    steps = len(test_index)
    # The naive forecast repeats the last value seen
    forecasts = {"Naive (last value)": pd.Series(float(train.iloc[-1]), index=test_index)}
    if period:
        # Seasonal naive: each month repeats the same month of the last year seen
        last_season = train.iloc[-period:].to_numpy(dtype=float)
        forecasts["Seasonal naive"] = pd.Series(
            [last_season[i % period] for i in range(steps)], index=test_index
        )
    forecasts[f"Moving average (n={n})"] = flat_forecast(moving_average(train, n=n), test_index)
    for alpha in alphas:
        forecasts[f"Exp. smoothing (alpha={alpha})"] = flat_forecast(
            exponential_smoothing(train, alpha=alpha), test_index
        )
    trend_labels = {"linear": "Linear trend", "quadratic": "Quadratic trend",
                    "seasonal": "Trend + seasonal", "log seasonal": "Log trend + seasonal"}  # fmt: skip
    for kind in trends:
        if kind == "log seasonal":
            # Fit trend + seasonal dummies to log values, then exponentiate back
            log_model = fit_trend(np.log(train), "seasonal", period=period)
            forecasts[trend_labels[kind]] = np.exp(log_model.forecast(steps))
        else:
            forecasts[trend_labels[kind]] = fit_trend(train, kind, period=period).forecast(steps)
    return forecasts


yearly_forecasts = holdout_forecasts(
    yearly_train, yearly_test.index, trends=("linear", "quadratic")
)
holdout_yearly = accuracy_table(yearly_test, yearly_forecasts).sort_values("RMSE")
holdout_yearly

# %%
forecast_comparison_plot(
    yearly,
    yearly_forecasts,
    split_at=yearly_test.index[0] - 0.5,
    title="Yearly totals: holdout forecasts from 1949-1957",
    ylabel="Passengers (thousands)",
)
plt.show()

# %% [markdown]
# ## Month by month
#
# The same data as 144 monthly totals, in thousands of passengers. The task here is the
# next twelve months.

# %%
print(f"{len(passengers)} months, {passengers.index.min():%b %Y} to {passengers.index.max():%b %Y}")

fig, ax = plt.subplots(figsize=(11, 4.5))
ax.plot(passengers.index, passengers.to_numpy(), marker="o", markersize=3)
ax.set_title("Monthly international airline passengers", fontsize=14, fontweight="bold")
ax.set_xlabel("Month")
ax.set_ylabel("Passengers (thousands)")
plt.show()

# %% [markdown]
# Three things stand out:
#
# * a strong upward trend;
# * a pattern that repeats every year and peaks in summer;
# * yearly swings that grow as passenger numbers grow.
#
# The average for each calendar month shows which month has the most passengers. That
# month becomes the reference season below.

# %%
month_means = seasonal_means(passengers, period=12)
month_means.to_frame("mean passengers").T

# %% [markdown]
# ### Trend, trend plus seasons, and a curved trend
#
# * `passengers ~ Time`: trend only.
# * `passengers ~ Time + 11 month dummies`: a dummy is a 0/1 column, one per month. The
#   peak month is the reference and gets no dummy. Each month's coefficient is how many
#   thousand passengers it averages below the peak month, with the trend held fixed.
# * `passengers ~ Time + Time_squared`: a trend that bends upward.
# * `log(passengers) ~ Time + 11 month dummies`: the same seasonal model on a log
#   scale. Each month is then roughly a share below the peak month, so the swings grow
#   with the level. You exponentiate its forecasts (undo the log) to get passengers
#   back.
#
# The in-sample table again covers different periods in each row. The naive forecast
# skips the first month and the seasonal naive forecast the first twelve, while the
# trend lines cover all 144 months.

# %%
linear_fit = fit_trend(passengers, "linear")
seasonal_fit = fit_trend(passengers, "seasonal", period=12)
quadratic_fit = fit_trend(passengers, "quadratic")

print(f"Slope coefficient for trend: {linear_fit.params['Time']:.2f} thousand per month")
print(f"Reference month (highest mean): {seasonal_fit.reference_label}")
seasonal_fit.params.to_frame("coefficient").T

# %%
in_sample_passengers = accuracy_table(
    passengers,
    {"Naive (last value)": passengers.shift(1), "Seasonal naive": passengers.shift(12),
     "Linear trend": linear_fit.fitted, "Trend + seasonal": seasonal_fit.fitted,
     "Quadratic trend": quadratic_fit.fitted},
)  # fmt: skip
in_sample_passengers

# %% [markdown]
# ### Holdout: the last two years
#
# You rebuild all methods on the first ten years. Then you ask each for the final 24
# months. Two naive forecasts set the bar. One repeats the last month. The seasonal
# naive repeats the last twelve months, so each month gets its value from a year
# earlier.

# %%
passengers_holdout = 24
passengers_train = passengers.iloc[:-passengers_holdout]
passengers_test = passengers.iloc[-passengers_holdout:]
passenger_trends = ("linear", "quadratic", "seasonal", "log seasonal")

passengers_forecasts = holdout_forecasts(
    passengers_train, passengers_test.index, trends=passenger_trends, period=12
)
holdout_passengers = accuracy_table(passengers_test, passengers_forecasts).sort_values("RMSE")
holdout_passengers

# %%
fig, ax = plt.subplots(figsize=(12, 5))
forecast_comparison_plot(
    passengers.iloc[-60:],
    passengers_forecasts,
    split_at=passengers_test.index[0],
    title="Passengers: holdout forecasts for the last 24 months",
    ylabel="Passengers (thousands)",
    ax=ax,
)
plt.show()

# %% [markdown]
# The additive seasonal model gives each month the same bump, in passengers, every year.
# It gets the shape of the year right. But its swings are the same size every year,
# while the real swings keep growing. So it falls short of the summer peaks in the
# holdout years. The log model lets the swings grow.
#
# ### Rolling origin: one year ahead, six times
#
# One 24-month holdout is a single test. It also asks for two years ahead, while the
# task is twelve months. So the seasonal naive forecast has to repeat 1958 twice.
#
# A rolling origin gives a fairer and fuller picture. The origin is the point where the
# forecast starts. For each of the last six years, you refit every method on all earlier
# months. Then you forecast that year's twelve months.
#
# The mean RMSE says which method is best on average. The spread (`std`, the standard
# deviation) shows how much that varies from year to year.

# %%
test_years = sorted(passengers.index.year.unique())[-6:]
rolling_rows = {}
for year in test_years:
    train = passengers[passengers.index.year < year]
    test = passengers[passengers.index.year == year]
    year_forecasts = holdout_forecasts(train, test.index, trends=passenger_trends, period=12)
    rolling_rows[year] = {name: rmse(test, forecast) for name, forecast in year_forecasts.items()}

rolling_rmse = pd.DataFrame(rolling_rows)  # one row per method, one column per test year
rolling_rmse["mean"] = rolling_rmse[test_years].mean(axis=1)
rolling_rmse["std"] = rolling_rmse[test_years].std(axis=1)
rolling_rmse = rolling_rmse.sort_values("mean")
rolling_rmse.round(1)

# %%
wins = (rolling_rmse.loc["Trend + seasonal", test_years]
        < rolling_rmse.loc["Seasonal naive", test_years])  # fmt: skip
print(f"Trend + seasonal beats seasonal naive in {wins.sum()} of {len(test_years)} years")
wins_log = (rolling_rmse.loc["Log trend + seasonal", test_years]
            < rolling_rmse.loc["Trend + seasonal", test_years])  # fmt: skip
print(f"Log trend + seasonal beats trend + seasonal in {wins_log.sum()} of {len(test_years)} years")
recent = rolling_rmse[test_years[-3:]].mean(axis=1).sort_values()
print(f"Mean RMSE over the last three origins ({test_years[-3]}-{test_years[-1]}):")
print(recent.round(1).head(3).to_string())

# %% [markdown]
# ### The next twelve months
#
# You take the method with the lowest mean rolling-origin RMSE. Then you refit it on
# all 144 months.
# Its mean is the best of nine, so it looks a little better than the method really is.

# %%
best_passengers = rolling_rmse.index[0]
print(f"Best on the rolling origin: {best_passengers}")

passengers_next = holdout_forecasts(
    passengers, future_index(passengers.index, 12), trends=passenger_trends, period=12
)[best_passengers]

passengers_next.index = passengers_next.index.strftime("%b %Y")
passengers_next.round(0).to_frame("forecast (thousands)").T

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **In-sample scores pick the wrong yearly model.** Fitted to all twelve years, the
#   quadratic trend tracks the yearly totals best (RMSE 90.37 thousand, the typical
#   miss). Rebuilt on 1949-1957, it forecasts 1958-1960 with RMSE 413.79, while the
#   straight line gets 270.17 and the naive forecast 858.61. So a good fit to the past
#   does not mean a good forecast.
# * **The straight line misses the yearly holdout by under 4% on average.** Its MAPE is
#   3.80%, against 13.31% for the naive forecast. Three test years is very few, so
#   treat small gaps in the ranking as ties. The line is also the best of six methods
#   scored on the same three years, so its score looks a little better than it is.
# * **On a growing series, flat forecasts fall behind.** The naive forecast (RMSE
#   858.61) and the smoothers (1040.76 to 1741.31) score far worse than the straight
#   line (270.17). They repeat an old level, so they miss all of the growth.
# * **Month by month, the log trend plus monthly dummies is best on average.** Over six
#   one-year-ahead tests (1955-1960), its mean RMSE is 26.7 thousand passengers a
#   month, against 41.6 for the seasonal naive. It is the best of nine methods' mean
#   scores, so 26.7 looks a little better than the method really is. It beats the
#   additive trend plus dummies (37.3) in 5 of 6 years, but not in 1958 (46.3 against
#   33.4). Its std of
#   16.4, against 7.8 for the additive model, shows its score swings a lot from year to
#   year.
# * **That average lead comes from the three oldest test years.** In 1955-1957 the log
#   model scores 11.8, 10.5, and 13.8. Over 1958-1960 its mean RMSE is 41.4, against
#   40.6 for trend plus dummies and 39.0 for the seasonal naive, so it is a tie at best.
#   The 1961 forecast uses the log model, so treat its edge as uncertain.
# * **Trend plus dummies beats the seasonal naive on average, but not every year.** Its
#   mean RMSE is 37.3 against 41.6, and it wins in 5 of 6 years. In 1958 the seasonal
#   naive scores 17.0 against its 33.4.
# * **Methods with no seasonal part trail far behind.** Trend alone (60.8), the
#   quadratic trend (58.8), the naive forecast (85.4), and the flat smoothers (75.5 to
#   92.6) all score worse than the seasonal naive (41.6). They cannot follow both growth
#   and seasons.
# * **One 24-month holdout cannot separate the two seasonal models.** On RMSE it is a
#   tie: 46.87 for the log model and 47.94 for the additive one, against 76.99 for the
#   seasonal naive. The additive model is ahead on MAE (34.64 against 42.97) and MAPE
#   (6.88% against 9.94%). One test that asks for two years ahead is weaker evidence
#   than the six rolling-origin tests.
# * **July is the peak month, and the additive model's seasonal swings stay the same
#   size.** With the trend held fixed, it puts November 129 thousand passengers below
#   July, and January 94 thousand below. So it falls short of the summer peaks, which
#   keep growing.
# * **The log model forecasts 698 thousand passengers for July 1961.** Its swings grow
#   with the level, as the real ones do. Its edge over the additive model is uncertain,
#   as shown above.
# * **Keep a method only if it beats the naive forecast on a holdout.** Always include
#   the naive forecast in the test. Where the series is long enough, repeat the test
#   over several origins, because one test can mislead.
# * **Regression on time needs a clear trend and a repeating pattern to follow.** This
#   series has both. On a series with no steady direction, regression on time has
#   nothing to follow. The natural next method to test is Holt-Winters smoothing, which
#   follows a trend and a season.
#
# ## Reuse
#
# * Template: `templates/07-time-series/forecast_baselines.py`
# * Functions: `dskit.timeseries.smoothing.moving_average`, `exponential_smoothing`,
#   `one_step_forecasts`, `flat_forecast`; `dskit.timeseries.trend.fit_trend` (linear,
#   quadratic, seasonal) with `TrendModel.forecast`, `seasonal_means`, `future_index`;
#   `dskit.timeseries.errors.mae`, `mse`, `rmse`, `mape`, `accuracy_table`;
#   `dskit.eda.plots.forecast_comparison_plot`.
