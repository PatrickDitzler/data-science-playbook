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
# it costs nothing.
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
    wins = (scores["model"] < scores["seasonal naive"]).sum()
    print(
        f"{label}: the model beats the seasonal naive forecast at {wins} of {len(scores)} origins"
    )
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
# ignores the season, so it is far behind both.

# %% [markdown]
# ## Daily departures, a week ahead
#
# 365 days of flight counts. Weekdays are busy and Saturdays are quiet, so the season is
# one week. The model reads the 14 values from 7 to 20 days back, the day of the week,
# and the month. There are 20 origins, one week apart.

# %%
flights = load_dataset("nycflights13")
days = pd.to_datetime(flights[["year", "month", "day"]])
daily = flights.groupby(days).size().astype(float).asfreq("D", fill_value=0)
daily.index.name = "day"
print(f"{len(daily)} days, {daily.mean():.0f} departures a day on average")
daily_options = {"horizon": 7, "period": 7, "n_lags": 14, "calendar": ["day_of_week", "month"]}
daily_scores, daily_forecasts = run(
    daily, "daily departures", n_origins=settings.pick(3, 20), step=7, **daily_options
)
daily_scores

# %% [markdown]
# ## Why the model helps on one series and not the other
#
# The model learns the change from the seasonal naive forecast. It can only help if that
# change follows a pattern. The cell below measures the change for each series: its
# average, and how often it is above zero.

# %%
rows = {}
series_options = [("airline", airline, air_options), ("daily", daily, daily_options)]
for label, series, options in series_options:
    # The target is the change from the seasonal naive forecast
    change = feature_table(series, **options)["target"].dropna()
    rows[label] = {
        "average change": change.mean(),
        "% above zero": 100 * change.gt(0).mean(),
        "average size": change.abs().mean(),
    }
pd.DataFrame(rows).T.round(1)

# %% [markdown]
# For passengers, this year's month is almost always above last year's, by a fairly
# steady amount, so the seasonal naive forecast is too low in a way the model can learn.
# For departures, this week's day is above last week's about half the time, and the
# average change is close to zero. There is little for the model to learn, so it mostly
# adds noise of its own.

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
    ax.set_title(title)
    ax.legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Findings
#
# * Airline passengers: the model beats the seasonal naive forecast at 7 of 8 origins,
#   with an average MAE of 29.0 thousand passengers a month against 41.0.
# * Daily departures: the model beats it at only 4 of 20 origins, with an average MAE
#   of 38.3 flights a day against 30.0. The seasonal naive forecast is better.
# * The difference matches how steady the change from one season back is. Passenger
#   numbers are above last year's in 96.2% of months, by 31.8 thousand on average.
#   Departures are above last week's on 48.6% of days, by -0.1 on average.
# * Lag and calendar features are worth trying when the change from one season back
#   follows a pattern, such as steady growth. Always score them against the seasonal
#   naive forecast first: here, on one of two series, it was the better choice.
#
# **Limits:** two series, one model, and one set of settings. Other settings, or
# features such as holidays, might help the daily series. They would need a fresh
# backtest, not one chosen after seeing these scores.
