# 04 Classification

## Use this when
You want to predict a yes/no (or one-of-several) outcome for each case.
Example: "Which customers are likely to file an insurance claim next year?"

## Your data needs
- One row per case, a [target](../../docs/glossary.md#data-and-set-up) column with two (or a few) labels, and feature columns.
- At least about 100 examples of the rarer label, and more if it is rarer still.
- Know what a missed "yes" costs compared with a false alarm.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Standard yes/no prediction | `binary_classification` |
   | Three or more classes | `multiclass_classification` (per-class recall, [macro and weighted averages](../../docs/glossary.md#scores-for-predicting-categories)) |
   | "Yes" is a quarter of rows or fewer | `imbalanced_classification` (favors a lower threshold) |
   | You want a neural network on a table | `keras_tabular_classifier` (fit a tree model first as the baseline) |
   | You are explaining groups from clustering, or routing messages to teams | `explain_groups` (XGBoost) |
   | Someone asks "why did it say that?" | `explain_a_model` ([SHAP and LIME](../../docs/glossary.md#fitting)) |
2. Run `uv run dskit new 04-classification/<template> projects/<name>` and fill in `CONFIG`: the target, the "yes" label, the column lists, and the metric that matches the cost.
3. The template sets aside a [test set](../../docs/glossary.md#splitting-and-validation) first, with the same share of each label on both sides.
4. Compare models against a [baseline](../../docs/glossary.md#splitting-and-validation) that always guesses the most common label: `dskit.tabular.model_selection.compare_models` with `classifiers`.
5. Choose the [threshold](../../docs/glossary.md#scores-for-predicting-categories) (the score at or above which you say "yes") on predictions from data each model did not train on: `dskit.tabular.thresholds.threshold_table`, `best_threshold`, `threshold_for_recall`.
6. Score once on the test set: `dskit.tabular.metrics.classification_summary`, `confusion_heatmap`.

## A good result looks like
- A metric chosen for the cost of errors, beating the baseline.
- [Recall](../../docs/glossary.md#scores-for-predicting-categories) is the share of real cases found and precision the share of flags that are right; [F1](../../docs/glossary.md#scores-for-predicting-categories) and [PR-AUC](../../docs/glossary.md#scores-for-predicting-categories) balance the two.
- The chosen threshold in plain words: "catches 80% of claims, 1 in 4 flags is a real claim".
- Plausible: [ROC-AUC](../../docs/glossary.md#scores-for-predicting-categories) from 0.7 to 0.9 on messy human data (0.5 is guessing, 1 is perfect); suspicious: accuracy equal to the share of the most common label, or ROC-AUC near 1.

## Watch out for
- [Wrong metric for imbalanced classes](../../docs/pitfalls.md#wrong-metric-for-imbalanced-classes)
- [Default threshold accepted without thought](../../docs/pitfalls.md#default-threshold-accepted-without-thought)
- [Test set reused for tuning](../../docs/pitfalls.md#test-set-reused-for-tuning)
- [Scores that are too good to be true](../../docs/pitfalls.md#scores-that-are-too-good-to-be-true)
- [Explanations read as causes](../../docs/pitfalls.md#explanations-read-as-causes): check additivity, permutation importance, and LIME stability.
- Run `evaluation-skeptic` and `leakage-auditor`, or `review-analysis` for all applicable checks.
