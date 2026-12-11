# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # When lag features beat the seasonal naive forecast, and when they don't
#
# **Does a machine learning model that reads past values and the calendar forecast
# better than "same as one season ago"?** The seasonal naive forecast repeats the value
# from one season back: last year's month, or last week's day. It is hard to beat, and
# it costs nothing. Here the model beats it on one series of two. On neither series does
# the model beat the best simple forecast.
#
# This notebook turns each series into a table that a
# [gradient boosting](../../../docs/glossary.md#fitting) model can learn from:
#
# * **lag features:** the value a fixed number of periods back;
# * **calendar features:** the month, or the day of the week.
#
# Tree models cannot predict values beyond the ones they trained on, so the model learns
# the *change* from the seasonal naive forecast, not the value itself.
#
# The same steps run on two series:
#
# * monthly airline passengers, forecast a year ahead;
# * daily departures from New York City airports, forecast a week ahead.
#
# Each forecast is scored by a **rolling backtest**: forecast from several start points
# (origins), each time training only on the periods before it. The model settings are
# fixed before any score is seen, and they are the same for both series, so neither
# result is tuned to look good.
#
# The model is scored against three simple forecasts:
#
# * **naive:** repeat the last value;
# * **seasonal naive:** repeat the value one season back;
# * **seasonal naive plus drift:** the same, plus one number. Drift is the average
#   change from one season to the next in the training periods.
#
# **Data:** monthly international airline passengers 1949-1960 in thousands, Box and
# Jenkins (R `datasets` package, public domain). All 2013 departures from New York City
# airports (nycflights13 R package, CC0).

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dskit import settings
from dskit.data import load_dataset
from dskit.timeseries.features import backtest, feature_table

pd.set_option("display.precision", 1)
print("FAST mode" if settings.FAST else "full data")


def make_model():
    """The same cautious settings for both series, fixed in advance."""
    return HistGradientBoostingRegressor(
        learning_rate=0.05, min_samples_leaf=5, max_iter=200, random_state=settings.SEED
    )


def run(series, label, **options):
    """Backtest the model, print the summary, and return the scores and forecasts."""
    scores, forecasts = backtest(series, make_model, **options)
    print(f"{label}: at how many of {len(scores)} origins the model beats each simple forecast")
    for simple in ["seasonal naive", "seasonal naive + drift"]:
        print(f"  {simple}: {(scores['model'] < scores[simple]).sum()} of {len(scores)}")
    print(scores.mean().rename("average MAE").to_string())
    return scores, forecasts


# %% [markdown]
# ## Airline passengers, a year ahead
#
# 144 months with steady growth and a yearly pattern that grows with it. The model reads
# the 12 values from 12 to 23 months back and the month. There are 8 origins, 3 months
# apart, so the last 3 years are forecast several times over.

# %%
airline = load_dataset("air_passengers")
airline = airline.assign(month=pd.to_datetime(airline["month"])).set_index("month")["passengers"]
airline = airline.astype(float).asfreq("MS")
air_options = {"horizon": 12, "period": 12, "n_lags": 12, "calendar": ["month"]}
air_scores, air_forecasts = run(
    airline, "airline", n_origins=settings.pick(2, 8), step=3, **air_options
)
air_scores

# %% [markdown]
# The table gives the MAE (mean absolute error, the typical size of a miss, in thousands
# of passengers a month) at each origin. The naive forecast repeats the last value and
# ignores the season, so it is far behind the rest. The model beats the seasonal naive
# forecast, but seasonal naive plus drift beats the model.

# %% [markdown]
# ## Daily departures, a week ahead
#
# 365 days of flight counts. Weekdays are busy and Saturdays are quiet, so the season is
# one week. The model reads the 14 values from 7 to 20 days back and the day of the
# week. The month is left out: with one year of data, each test week can fall in a month
# the model has never seen. There are 20 origins, one week apart.

# %%
flights = load_dataset("nycflights13")
days = pd.to_datetime(flights[["year", "month", "day"]])
daily = flights.groupby(days).size().astype(float).asfreq("D", fill_value=0)
daily.index.name = "day"
print(f"{len(daily)} days, {daily.mean():.0f} departures a day on average")
daily_options = {"horizon": 7, "period": 7, "n_lags": 14, "calendar": ["day_of_week"]}
daily_scores, daily_forecasts = run(
    daily, "daily departures", n_origins=settings.pick(3, 20), step=7, **daily_options
)
daily_scores

# %% [markdown]
# ## What there is to learn on each series
#
# The model learns the change from the seasonal naive forecast. It can only help if that
# change follows a pattern. The cell below measures the change for each series: its
# average, and how often it is above zero.

# %%
rows = {}
series_options = [("airline", airline, air_options), ("daily", daily, daily_options)]
for label, series, options in series_options:
    change = feature_table(series, **options)["target"].dropna()
    rows[label] = {
        "average change": change.mean(),
        "% above zero": 100 * change.gt(0).mean(),
        "average size": change.abs().mean(),
    }
pd.DataFrame(rows).T.round(1)

# %% [markdown]
# For passengers, this year's month is almost always above last year's, by a fairly
# steady amount. So the seasonal naive forecast is too low, and adding the average change
# (the drift) fixes most of that. The model learns part of the same rise, but less well
# than that one average does.
# For departures, this week's day is above last week's about half the time, and the
# average change is close to zero. There is little for the model or the drift to add, so
# the model mostly adds noise of its own.

# %%
fig, axes = plt.subplots(2, 1, figsize=(10, 7))
for ax, series, forecasts, title in [
    (axes[0], airline, air_forecasts, "Airline passengers, last origin"),
    (axes[1], daily, daily_forecasts, "Daily departures, last 3 origins"),
]:
    origins = (
        sorted(forecasts["origin"].unique())[-3:]
        if series is daily
        else [forecasts["origin"].max()]
    )
    shown = forecasts[forecasts["origin"].isin(origins)]
    series.loc[shown.index.min() - pd.Timedelta(days=60) :].plot(
        ax=ax, color="black", label="actual"
    )
    shown["model"].plot(ax=ax, marker=".", linestyle="none", label="model")
    shown["seasonal naive"].plot(ax=ax, marker="x", linestyle="none", label="seasonal naive")
    shown["seasonal naive + drift"].plot(
        ax=ax, marker="+", linestyle="none", label="seasonal naive + drift"
    )
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Findings
#
# * Airline passengers: the model beats the seasonal naive forecast at 7 of 8 origins,
#   with an average MAE of 29.0 thousand passengers a month against 41.0.
# * A simpler forecast beats the model on the same series. Seasonal naive plus drift has
#   an average MAE of 21.0, and the model beats it at only 1 of 8 origins. So the model
#   learned little more than the average yearly rise, and less well than one average
#   does.
# * Daily departures: the model beats the seasonal naive forecast at only 4 of 20
#   origins, with an average MAE of 36.0 flights a day against 30.0. Drift does not help
#   here (30.5), so the plain seasonal naive forecast is the best of the four.
# * The change from one season back explains both results. Passenger numbers are above
#   last year's in 96.2% of months, by 31.8 thousand on average, which is what drift
#   adds. Departures are above last week's on 48.6% of days, by -0.1 on average, so
#   there is nothing steady to add.
# * On neither series do lag and calendar features beat the best simple forecast. Score
#   a model against the seasonal naive forecast with and without drift before you keep
#   it.
#
# **Limits:** two series, one model, and one set of settings. The 8 airline origins are
# 3 months apart and forecast 12 months each, so they overlap and are not 8 separate
# tests. Other settings, or features such as holidays, might help the daily series.
# They would need a fresh backtest, not one chosen after seeing these scores.
