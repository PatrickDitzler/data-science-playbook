# When lag features beat the seasonal naive forecast, and when they don't

This example asks whether a model that reads past values and the calendar forecasts better than "same as one season ago".
It runs the same gradient boosting model on two series: monthly airline passengers a year ahead, and daily New York City departures a week ahead.
The model beats the seasonal naive forecast on one series of two, and on neither does it beat the best simple forecast.
Each forecast is scored by a rolling backtest, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to turn a time series into a table of lag features, values a fixed number of periods back, and calendar features, such as the month.
- Why a tree model learns the change from the seasonal naive forecast, the value one season back, and not the value itself.
- How to score a forecast with a rolling backtest: forecast from several start points, each time training only on the periods before it.
- How to fix the model settings before you see any score, so the comparison stays fair.
- How to check whether there is anything for the model to learn before you trust it.
- Why a model must also beat the seasonal naive forecast plus drift, the average change from one season to the next.

## Result
**On neither series does the model beat the best simple forecast.**
For airline passengers, the model beats the seasonal naive forecast at 7 of 8 origins, with an average MAE of 29.0 thousand passengers a month against 41.0.
But seasonal naive plus drift, which adds the average change from a year before, scores 21.0, and the model beats it at only 1 of 8 origins.
For daily departures, the model beats the seasonal naive forecast at only 4 of 20 origins, with an average MAE of 36.0 flights a day against 30.0.
Passenger numbers are above last year's in 96.2% of months, a steady rise that one average captures better than the model does.
Departures are above last week's on 48.6% of days, so there is little to learn.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: monthly international airline passengers 1949-1960, Box and Jenkins, via the R `datasets` package (public domain), and all 2013 departures from New York City airports, nycflights13 R package (CC0).
  `uv run poe fetch` downloads both, and a copy of the airline data is committed in `data/sample/`.
- Template: [`templates/07-time-series/forecast_with_features.py`](../../../templates/07-time-series/forecast_with_features.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[time series](../../../docs/glossary.md#patterns-time-and-text), [lag feature](../../../docs/glossary.md#patterns-time-and-text), [seasonal naive forecast](../../../docs/glossary.md#patterns-time-and-text), [gradient boosting](../../../docs/glossary.md#fitting), [rolling backtest](../../../docs/glossary.md#splitting-and-validation), [MAE](../../../docs/glossary.md#scores-for-predicting-numbers), [FAST mode](../../../docs/glossary.md#data-and-set-up)
