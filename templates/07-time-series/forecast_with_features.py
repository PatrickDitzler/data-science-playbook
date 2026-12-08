# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Forecast with features template
#
# Can a model that reads past values and the calendar forecast better than "same as one
# season ago"? This [template](../../docs/glossary.md#data-and-set-up) is a notebook you
# copy and point at your own [time series](../../docs/glossary.md#patterns-time-and-text).
# It turns the series into a table that any model can learn from:
# * **lags:** the value 12 periods back, 13 periods back, and so on;
# * **calendar columns:** the month, or the day of the week.
#
# A [gradient boosting](../../docs/glossary.md#fitting) model learns from that table.
# Tree models cannot predict values beyond the ones they trained on, so a rising series
# would beat them. So the model learns the *change* from the
# [seasonal naive forecast](../../docs/glossary.md#patterns-time-and-text) (the value one
# season back), not the value itself. If it learns nothing useful, it falls back to the
# seasonal naive forecast.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. The demo forecasts monthly airline
# passengers a year ahead.
#
# The steps:
# 1. Plot the series and look at the feature table.
# 2. Run a [rolling backtest](../../docs/glossary.md#splitting-and-validation): forecast
#    from several start points (origins), each time training only on the periods before
#    it.
# 3. Compare the model with the seasonal naive and naive forecasts at every origin, by
#    [MAE](../../docs/glossary.md#scores-for-predicting-numbers).
# 4. Keep the model only if it beats the seasonal naive forecast at most origins, then
#    forecast ahead.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/07-time-series/forecast-with-features/`. It runs the same steps on
# a series where the features help and on one where they do not.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "air_passengers",
    # The date column, and the number column to forecast. One row per period, no gaps.
    "TIME": "month",
    "VALUE": "passengers",
    # How far apart the periods are: "MS" for months, "D" for days, "W" for weeks.
    "FREQ": "MS",
    # How many periods make one season: 12 for months, 7 for days with a weekly pattern.
    "PERIOD": 12,
    # How many periods ahead to forecast. At most one season (PERIOD).
    "HORIZON": 12,
    # How many past values the model reads, starting HORIZON periods back.
    "N_LAGS": 12,
    # Calendar columns: any of "month", "day_of_week", "day_of_year", "quarter".
    "CALENDAR": ["month"],
    # The backtest: how many start points, and how many periods apart.
    "N_ORIGINS": 6,
    "STEP": 6,
    # Gradient boosting settings. A slower learning rate and bigger leaves make a more
    # cautious model, which matters on a short series.
    "LEARNING_RATE": 0.05,
    "MIN_SAMPLES_LEAF": 5,
    "MAX_ITER": 200,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from dskit import settings
from dskit.data import load_table
from dskit.timeseries.features import backtest, feature_table, forecast_ahead

pd.set_option("display.precision", 1)
df = load_table(CONFIG["DATA"])
df[CONFIG["TIME"]] = pd.to_datetime(df[CONFIG["TIME"]])
series = df.sort_values(CONFIG["TIME"]).set_index(CONFIG["TIME"])[CONFIG["VALUE"]].astype(float)
series = series.asfreq(CONFIG["FREQ"])
print(f"{len(series)} periods, {series.index[0]:%Y-%m-%d} to {series.index[-1]:%Y-%m-%d}; "
      f"gaps: {series.isna().sum()}")  # fmt: skip
feature_options = {"horizon": CONFIG["HORIZON"], "period": CONFIG["PERIOD"],
                   "n_lags": CONFIG["N_LAGS"], "calendar": CONFIG["CALENDAR"]}  # fmt: skip


def make_model():
    """A fresh, untrained model. The backtest needs a new one at every origin."""
    return HistGradientBoostingRegressor(
        learning_rate=CONFIG["LEARNING_RATE"], min_samples_leaf=CONFIG["MIN_SAMPLES_LEAF"],
        max_iter=CONFIG["MAX_ITER"], random_state=settings.SEED,
    )  # fmt: skip


fig, ax = plt.subplots(figsize=(10, 4))
series.plot(ax=ax)
ax.set_title(CONFIG["VALUE"])
plt.show()

# %% [markdown]
# ## The feature table
#
# One row per period. Each lag column holds an earlier value of the series. The
# `target` is what the model learns: the value minus the seasonal naive forecast. The
# first rows have gaps, because their past is not in the data, and are left out of
# training.

# %%
feature_table(series, **feature_options).tail()

# %% [markdown]
# ## Rolling backtest
#
# At each origin, the model trains on the periods before it and forecasts the next
# `HORIZON` periods. The table gives the MAE (the typical size of a miss, in the
# series' own units) at each origin for the model and the two simple forecasts.

# %%
n_origins = settings.pick(2, CONFIG["N_ORIGINS"])
scores, forecasts = backtest(
    series, make_model, n_origins=n_origins, step=CONFIG["STEP"], **feature_options
)

wins = (scores["model"] < scores["seasonal naive"]).sum()
print(f"model beats the seasonal naive forecast at {wins} of {len(scores)} origins")
print(scores.mean().rename("average MAE").to_string())
scores

# %%
last_origin = forecasts[forecasts["origin"] == forecasts["origin"].max()]
fig, ax = plt.subplots(figsize=(10, 4))
series.iloc[-4 * CONFIG["PERIOD"] :].plot(ax=ax, color="black", label="actual")
last_origin["model"].plot(ax=ax, label="model")
last_origin["seasonal naive"].plot(ax=ax, linestyle="--", label="seasonal naive")
ax.set_title("The last backtest origin")
ax.legend()
plt.show()

# %% [markdown]
# ## Forecast ahead
#
# Keep the model only if it beats the seasonal naive forecast at most origins and on
# average. Then train it on the whole series and forecast the next `HORIZON` periods.
# Otherwise, use the seasonal naive forecast: it is simpler and was better.

# %%
# The seasonal naive forecast repeats the last season seen.
ahead = forecast_ahead(series, make_model(), **feature_options).to_frame("model")
season_start = len(series) - CONFIG["PERIOD"]
ahead["seasonal naive"] = series.iloc[season_start : season_start + CONFIG["HORIZON"]].to_numpy()
if wins > len(scores) / 2 and scores["model"].mean() < scores["seasonal naive"].mean():
    print("use the model's forecast")
else:
    print("use the seasonal naive forecast")
ahead
