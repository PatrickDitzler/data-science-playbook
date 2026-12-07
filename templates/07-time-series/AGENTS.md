# 07 Time series

## Use this when
You want to forecast the next values of something measured over time.
Example: "How many passengers will fly each month next year?"

## Your data needs
- A date (or period) column and a numeric value column, one row per period, with no gaps.
- For data with a yearly pattern, at least two full years (24 months for monthly data).
- Values recorded the same way throughout, with no change of definition partway through.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Any series: start here | `forecast_baselines` |
   | Past values or the calendar may help, and you have many seasons | `forecast_with_features` ([lag features](../../docs/glossary.md#patterns-time-and-text), gradient boosting) |
2. Run `uv run dskit new 07-time-series/<template> projects/<name>` and fill in `CONFIG` (date column, value column, holdout length, season length). Match the holdout to how far ahead you forecast.
3. Plot the series first, and note the trend, the repeating pattern ([seasonality](../../docs/glossary.md#patterns-time-and-text)), and odd points.
4. Hold out the last stretch of the series for testing (the [holdout](../../docs/glossary.md#splitting-and-validation)). Never shuffle the rows: the test must come after the data the model learns from, as real forecasts do.
5. Fit the simple methods: the naive forecast (repeat the last value) and the seasonal naive (repeat the last season). Then fit `dskit.timeseries.smoothing.moving_average`, `exponential_smoothing` (an average that gives recent values more weight), and trend models with `dskit.timeseries.trend.fit_trend`.
6. Score each on the holdout with `dskit.timeseries.errors.accuracy_table`, and plot them with `dskit.eda.plots.forecast_comparison_plot`.
7. Refit the best method on all the data and forecast ahead with `future_index`.
8. With `forecast_with_features`, score by a [rolling backtest](../../docs/glossary.md#splitting-and-validation) (`dskit.timeseries.features.backtest`), and keep the model only if it beats the seasonal naive at most origins.

## A good result looks like
- The chosen method beats the naive forecast and, for seasonal data, the seasonal naive on the holdout, in [MAE or RMSE](../../docs/glossary.md#scores-for-predicting-numbers). Both measure the typical size of a miss, and RMSE punishes big misses more.
- [MAPE](../../docs/glossary.md#scores-for-predicting-numbers), the average error as a percentage, in plain words: "typically off by about 6%".
- Plausible: errors that grow the further ahead you forecast.
- Suspicious: a holdout error far lower than the error when you test on other periods.

## Watch out for
- [Time-ordered data split at random](../../docs/pitfalls.md#time-ordered-data-split-at-random)
- [No baseline](../../docs/pitfalls.md#no-baseline): the naive forecast is often hard to beat.
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model): a short series supports only simple models.
- [Result within noise](../../docs/pitfalls.md#result-within-noise): a short holdout is a small test.
- Ask the `leakage-auditor` and `evaluation-skeptic` reviewers (in `ai/agents/`) to check the work.
