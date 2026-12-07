# 03 Regression

## Use this when
You want to predict a number, or see which factors are linked with it.
Example: "Predict each student's final grade from attendance and earlier grades."

## Your data needs
- One row per case, a numeric [target](../../docs/glossary.md#data-and-set-up) (the number to predict), and the [feature](../../docs/glossary.md#data-and-set-up) columns that predict it.
- At least a few hundred rows, and ideally ten or more rows per feature.
- You must know every feature at the moment you would make the prediction.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | You want to predict the number | `tabular_regression` |
   | You want to explain it (coefficients and p-values) | `ols_diagnostics` |
2. Run `uv run dskit new 03-regression/<template> projects/<name>` and fill in `CONFIG`: the target, the numeric, categorical, and ordinal columns, and the test size.
3. The template sets aside a [test set](../../docs/glossary.md#splitting-and-validation) first, so explore only the training set (`dskit.eda.plots.target_vs_feature_grid`, `correlation_heatmap`).
4. Build the model with `dskit.tabular.pipelines.make_pipeline` and `build_preprocessor`.
5. Compare models with `dskit.tabular.model_selection.compare_models` and `regressors`, against a [baseline](../../docs/glossary.md#splitting-and-validation) that always guesses the average. Tune one model with `tune`.
6. Score the chosen model once on the test set with `dskit.tabular.metrics.regression_report`. Check `dskit.eda.plots.residual_plot`: [residuals](../../docs/glossary.md#scores-for-predicting-numbers) are the gaps between guesses and real values.
7. Explanation route: `dskit.tabular.diagnostics.vif_table` ([VIF](../../docs/glossary.md#scores-for-predicting-numbers): how much an input overlaps with the others), `residual_diagnostic_plots`, `prediction_table`.
8. To show why the tuned model predicts a value, set `EXPLAIN` to `True` for [SHAP](../../docs/glossary.md#fitting), which splits each prediction into one share per input ([explaining-models.md](../../docs/explaining-models.md)).

## A good result looks like
- Test error clearly below the baseline: [RMSE and MAE](../../docs/glossary.md#scores-for-predicting-numbers) are typical miss sizes, in the target's units.
- Scores from [cross-validation](../../docs/glossary.md#splitting-and-validation) (refitting on several slices) vary less than the gap to the baseline.
- Residuals show no clear pattern against the predictions.
- Suspicious: [R²](../../docs/glossary.md#scores-for-predicting-numbers) (share of variation explained) above about 0.95 for human behavior, or one feature doing all the work.

## Watch out for
- [No baseline](../../docs/pitfalls.md#no-baseline)
- [Overfitting](../../docs/pitfalls.md#overfitting)
- [Target leakage](../../docs/pitfalls.md#target-leakage)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation) when you read coefficients
- [Explanations read as causes](../../docs/pitfalls.md#explanations-read-as-causes): SHAP must add up and agree with permutation importance (the score lost when one input is shuffled).
- Run `review-analysis` (all four reviewers) before you report.
