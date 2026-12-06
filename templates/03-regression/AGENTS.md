# 03 Regression

## Use this when
You want to predict a number, or see which factors are linked with it.
Example: "Predict each student's final grade from attendance and earlier grades."

## Your data needs
- One row per case, a numeric target (the number to predict) and the feature columns that predict it.
- At least a few hundred rows, and ideally ten or more rows per feature.
- You must know every feature at the moment you would make the prediction.

## Steps
1. To predict: `uv run dskit new 03-regression/tabular_regression projects/<name>`.
   To explain (coefficients and p-values): `03-regression/ols_diagnostics`.
2. Fill in `CONFIG`: the target, the numeric, categorical and ordinal columns, and the test size.
3. The template sets aside a test set first. Explore only the training set
   (`dskit.eda.plots.target_vs_feature_grid`, `correlation_heatmap`).
4. Build the model with `dskit.tabular.pipelines.make_pipeline` and `build_preprocessor`.
5. Compare models with `dskit.tabular.model_selection.compare_models` and `regressors`.
   The baseline always guesses the average. Tune one model with `tune`.
6. Score the chosen model once on the test set with `dskit.tabular.metrics.regression_report`.
   Check `dskit.eda.plots.residual_plot`. Residuals are the gaps between guesses and real values.
7. Explanation route: `dskit.tabular.diagnostics.vif_table` (VIF, variance inflation factor:
   how much an input overlaps with the others), `residual_diagnostic_plots`, `prediction_table`.
8. Asked why the tuned model predicts a value? Set `EXPLAIN` to `True` for SHAP, which splits
   each prediction into one share per input ([explaining-models.md](../../docs/explaining-models.md)).

## A good result looks like
- Test error clearly below the baseline. RMSE and MAE are typical miss sizes, in the target's units.
- Scores from cross-validation (refitting on several slices) vary less than the gap to the baseline.
- Residuals show no clear pattern against the predictions.
- Suspicious: R² (share of variation explained) above about 0.95 for human behaviour, or one feature doing all the work.

## Watch out for
- [No baseline](../../docs/pitfalls.md#no-baseline)
- [Overfitting](../../docs/pitfalls.md#overfitting)
- [Target leakage](../../docs/pitfalls.md#target-leakage)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation) when you read coefficients
- [Explanations read as causes](../../docs/pitfalls.md#explanations-read-as-causes): SHAP must add up and agree with permutation importance (the score lost when one input is shuffled).
- Run `review-analysis` (all four reviewers) before you report.
