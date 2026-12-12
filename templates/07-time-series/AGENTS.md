# 07 Time series

## Use this when
You want to forecast the next values of something measured over time.
Example: "How many passengers will fly each month next year?"

## Your data needs
- A date (or period) column and a numeric value column, one row per period, with no gaps.
- Enough history for the season, the previous values each forecast uses, and the periods you reserve for scoring.
- Values recorded the same way throughout, with no change of definition partway through.

## Steps
1. Start with `forecast_baselines`. Try `forecast_with_features` when you have many seasons and want to test [lag features](../../docs/glossary.md#patterns-time-and-text), values from earlier periods.
2. Run `uv run dskit new 07-time-series/<template> projects/<name>` and fill in `CONFIG`. Set `HORIZON` to how many periods ahead you need.
3. Check the dates against the expected schedule. Resolve missing or repeated dates with the owner. Never use future values to fill gaps.
4. Reserve the periods you will score before exploring the history. Never shuffle the rows. Plot the earlier values to see the trend and repeating pattern ([seasonality](../../docs/glossary.md#patterns-time-and-text)).
5. Compare each method with a naive forecast (repeat the last value) and, for seasonal data, a seasonal naive forecast (repeat the last season).

### Forecast baselines
1. Set `HOLDOUT` to match `HORIZON`. The [holdout](../../docs/glossary.md#splitting-and-validation) is the final stretch reserved for testing.
2. Use a [rolling origin](../../docs/glossary.md#splitting-and-validation) to forecast from several earlier dates. Pick the method with the lowest average error across those dates.
3. Score the chosen method and the naive forecasts once on the holdout. Then refit the chosen method on all the data and forecast ahead.

### Forecast with features
1. Match `FREQ` to the recorded dates. For example, `MS` means the first day of each month.
2. Use a [rolling backtest](../../docs/glossary.md#splitting-and-validation) to compare forecasts from several start dates. The third baseline adds the average seasonal change on rows with all past inputs available.
3. Keep the model only if it beats the best baseline on average and at more than half the start dates. This template has no separate final test. Check the choice on new periods before relying on it.

## A good result looks like
- The chosen method beats the naive forecast and, for seasonal data, the seasonal naive on the holdout, in [MAE or RMSE](../../docs/glossary.md#scores-for-predicting-numbers). Both measure the typical size of a miss, and RMSE punishes big misses more.
- Use [MAPE](../../docs/glossary.md#scores-for-predicting-numbers), the average error as a percentage, only when actual values stay away from zero.
- Report when a simple forecast wins. Dates shared by overlapping forecasts give less evidence than separate trials.
- Suspicious: a holdout error far lower than the error when you test on other periods.

## Watch out for
- [Time-ordered data split at random](../../docs/pitfalls.md#time-ordered-data-split-at-random)
- [No baseline](../../docs/pitfalls.md#no-baseline): the naive forecast is often hard to beat.
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model): a short series supports only simple models.
- [Result within noise](../../docs/pitfalls.md#result-within-noise): a short holdout is a small test.
- Ask the `leakage-auditor` and `evaluation-skeptic` reviewers (in `ai/agents/`) to check the work.
