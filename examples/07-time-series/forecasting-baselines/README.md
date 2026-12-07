# Three simple forecasters and how to choose between them

This example asks which forecast of airline passenger numbers you should trust, and how to tell.
It tests simple forecasters against the naive forecast, which repeats the last value, first on twelve yearly totals and then on 144 months.
Each method is scored on recent periods it never saw, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to forecast a [time series](../../../docs/glossary.md#patterns-time-and-text), values in time order, with a [baseline](../../../docs/glossary.md#splitting-and-validation): a simple method that any fancier one has to beat.
- How to forecast with a moving average and exponential [smoothing](../../../docs/glossary.md#patterns-time-and-text), averages that follow recent values.
- How to fit a regression on time with a straight trend, a curved trend, or one 0/1 column per month for the seasons.
- How to measure misses with [MAE and RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), the typical size of a miss, and [MAPE](../../../docs/glossary.md#scores-for-predicting-numbers), the typical miss as a percent.
- Why a [holdout](../../../docs/glossary.md#splitting-and-validation), recent periods the method never saw, is a fairer test than the data the method was built from.
- How to repeat the holdout test from several starting points (a rolling origin).

## Result
**Month by month, a trend plus monthly 0/1 columns on a log scale forecasts best on average, but its lead comes from the oldest test years.**
Over six one-year-ahead tests, its mean RMSE is 26.7 thousand passengers a month, against 41.6 for the seasonal naive forecast, which repeats last year.
RMSE is the typical size of a monthly miss, so the log model's typical miss is the smallest of the nine methods tested.
Over 1958-1960 alone its mean RMSE is 41.4, against 39.0 for the seasonal naive, so in recent years it is a tie at best.

## Terms
[time series](../../../docs/glossary.md#patterns-time-and-text), [smoothing](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [holdout](../../../docs/glossary.md#splitting-and-validation), [MAE and RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), [MAPE](../../../docs/glossary.md#scores-for-predicting-numbers), [FAST mode](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: monthly international airline passengers 1949-1960, Box and Jenkins, via the R `datasets` package (public domain).
  `uv run poe fetch` downloads it, and a copy is committed in `data/sample/`.
- Template: [`templates/07-time-series/forecast_baselines.py`](../../../templates/07-time-series/forecast_baselines.py)

## Run it

```powershell
uv run poe test-notebooks -k forecasting-baselines
```
