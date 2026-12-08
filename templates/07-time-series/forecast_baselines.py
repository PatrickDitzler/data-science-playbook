# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Forecast baselines template
#
# What will the next few periods of a number look like, and which simple method predicts
# it best? A number recorded in time order is a
# [time series](../../docs/glossary.md#patterns-time-and-text). Simple methods are often
# hard to beat. A fancier model is only worth using if it beats them. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data. The demo forecasts monthly airline passengers.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top), then run every cell from the top. Set `DATA`, `TIME`, `VALUE`, and `PERIOD`
# first.
#
# The steps:
# 1. Plot the series.
# 2. Hold out the last periods (the
#    [holdout](../../docs/glossary.md#splitting-and-validation)). Forecast them with
#    each method: naive (repeat the last value), seasonal naive (repeat the last
#    season), a [moving average](../../docs/glossary.md#patterns-time-and-text),
#    exponential smoothing, and trend lines.
# 3. Score each forecast against what really happened.
#    [MAE](../../docs/glossary.md#scores-for-predicting-numbers) (mean absolute error)
#    is the typical size of a miss, in the series' own units. RMSE (root mean squared
#    error) is similar but punishes big misses more. MSE is RMSE squared.
#    [MAPE](../../docs/glossary.md#scores-for-predicting-numbers) (mean absolute
#    percentage error) is the typical miss as a percentage.
# 4. Refit the best method on the whole series and forecast ahead.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/07-time-series/forecasting-baselines/`.

# %%
CONFIG = {
    # Your data: a built-in dataset name, or a path to your own CSV, Parquet, or Excel
    # file. List the built-in names with `uv run python -m dskit.doctor --datasets`.
    "DATA": "air_passengers",
    # The time column: dates, or period numbers such as years.
    "TIME": "month",
    # The number column to forecast.
    "VALUE": "passengers",
    # How many periods make one repeating cycle (season): 4 for quarters, 12 for months.
    # Set to None if the series has no repeating pattern. This skips the seasonal model.
    "PERIOD": 12,
    # How many of the latest periods to keep aside for scoring. Match it to HORIZON, so
    # the test asks how well each method forecasts as far ahead as you need. Use fewer
    # on a short series, so enough is left to learn from.
    "HOLDOUT": 12,
    # How many recent periods the moving average averages over. More periods give a
    # smoother forecast that reacts more slowly.
    "MA_N": 3,
    # Exponential smoothing averages past values, giving recent ones more weight. These
    # are the weights (alpha) to try, from 0 to 1. Near 1 follows recent values closely.
    # Near 0 gives a smoother, slower forecast.
    "ALPHAS": [0.3, 0.7],
    # Trend models to try: "linear" (straight line), "quadratic" (a curve), "seasonal"
    # (a straight line plus the repeating pattern).
    "TRENDS": ["linear", "quadratic", "seasonal"],
    # How many periods to forecast after the data ends. Errors grow the further ahead
    # you go, so ask only for as far as you need.
    "HORIZON": 12,
}

# %%
import matplotlib.pyplot as plt
import pandas as pd

from dskit.data import load_table
from dskit.eda.plots import forecast_comparison_plot
from dskit.timeseries.errors import accuracy_table
from dskit.timeseries.smoothing import exponential_smoothing, flat_forecast, moving_average
from dskit.timeseries.trend import fit_trend, future_index

pd.set_option("display.precision", 2)
df = load_table(CONFIG["DATA"])
if not pd.api.types.is_numeric_dtype(df[CONFIG["TIME"]]):
    df[CONFIG["TIME"]] = pd.to_datetime(df[CONFIG["TIME"]])
series = df.sort_values(CONFIG["TIME"]).set_index(CONFIG["TIME"])[CONFIG["VALUE"]].astype(float)
# The seasonal trend needs a PERIOD.
trends = [kind for kind in CONFIG["TRENDS"] if kind != "seasonal" or CONFIG["PERIOD"]]
print(f"{len(series)} periods, {series.index[0]} to {series.index[-1]}")

ax = forecast_comparison_plot(series, {}, title=CONFIG["VALUE"])
plt.show()


# %%
def forecasts_for(history, index):
    """Every configured method's forecasts for the periods in ``index``."""
    # The naive forecast repeats the last value. Every other method has to beat it.
    forecasts = {"Naive (last value)": pd.Series(float(history.iloc[-1]), index=index)}
    if CONFIG["PERIOD"]:
        # Seasonal naive: each period repeats the same period of the last season seen.
        last_season = history.iloc[-CONFIG["PERIOD"] :].to_numpy()
        repeated = [last_season[i % CONFIG["PERIOD"]] for i in range(len(index))]
        forecasts["Seasonal naive"] = pd.Series(repeated, index=index)

    forecasts[f"Moving average (n={CONFIG['MA_N']})"] = flat_forecast(
        moving_average(history, n=CONFIG["MA_N"]), index
    )
    for alpha in CONFIG["ALPHAS"]:
        forecasts[f"Exp. smoothing (alpha={alpha})"] = flat_forecast(
            exponential_smoothing(history, alpha), index
        )
    for kind in trends:
        trend = fit_trend(history, kind, period=CONFIG["PERIOD"])
        forecasts[f"{kind} trend"] = trend.forecast(len(index))
    return forecasts


# %% [markdown]
# ## Score on the holdout

# %%
train_part = series.iloc[: -CONFIG["HOLDOUT"]]
test_part = series.iloc[-CONFIG["HOLDOUT"] :]
holdout = forecasts_for(train_part, test_part.index)
scores = accuracy_table(test_part, holdout).sort_values("RMSE")
scores

# %%
forecast_comparison_plot(
    series, holdout, split_at=test_part.index[0], title="Holdout forecasts", ylabel=CONFIG["VALUE"]
)
plt.show()

# %% [markdown]
# ## Forecast ahead with the best method
#
# Keep a method only if it beats both naive rows above. One holdout is one test: treat
# methods within a few percent of each other as a tie. For a firmer choice, repeat the
# holdout at several end points, as the worked example does.

# %%
best_method = scores.index[0]
naive_rows = [name for name in scores.index if "naive" in name.lower()]
ahead = forecasts_for(series, future_index(series.index, CONFIG["HORIZON"]))[best_method]
print(f"best on the holdout: {best_method} (RMSE {scores.loc[best_method, 'RMSE']:.1f})")
print(f"best naive row: RMSE {scores.loc[naive_rows, 'RMSE'].min():.1f}")
ahead.to_frame(f"forecast ({best_method})")
