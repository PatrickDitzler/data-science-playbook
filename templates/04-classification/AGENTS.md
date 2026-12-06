# 04 Classification

## Use this when
You want to predict a yes/no (or one-of-several) outcome for each case.
Example: "Which customers are likely to file an insurance claim next year?"

## Your data needs
- One row per case, a target column with two (or a few) labels, and feature columns.
- At least about 100 examples of the rarer label. Use more if it is rarer still.
- Know what a missed "yes" costs compared with a false alarm.

## Steps
1. Run `uv run dskit new 04-classification/binary_classification projects/<name>`.
   "Yes" in a quarter of rows or fewer: `imbalanced_classification`. It favours a lower threshold.
   Neural network on a table: `keras_tabular_classifier`. Fit a tree model first as the baseline.
   Explain groups from clustering, or route messages to teams: `explain_groups` (XGBoost).
   Asked "why did it say that?": use `explain_a_model`. It shows SHAP and LIME. SHAP splits one
   prediction into a push from each feature. LIME fits a simple model to small changes of one row.
2. Fill in `CONFIG`: the target, the "yes" label, the column lists, and the metric that matches the cost.
3. The template sets aside a test set first, with the same share of each label on both sides.
4. Compare models against a baseline that always guesses the most common label:
   `dskit.tabular.model_selection.compare_models` with `classifiers`.
5. Choose the threshold, the score at or above which you say "yes": `dskit.tabular.thresholds.threshold_table`,
   `best_threshold`, `threshold_for_recall`. Use predictions on data each model did not train on.
6. Score once on the test set: `dskit.tabular.metrics.classification_summary`, `confusion_heatmap`.

## A good result looks like
- A metric chosen for the cost of errors, beating the baseline. Recall is the share of real cases found.
  Precision is the share of flags that are right. F1 and PR-AUC (area under the precision-recall curve) balance the two.
- The chosen threshold in plain words: "catches 80% of claims, 1 in 4 flags is a real claim".
- Plausible: ROC-AUC from 0.7 to 0.9 on messy human data. ROC-AUC is 0.5 for guessing and 1 for perfect.
- Suspicious: accuracy equal to the share of the most common label, or ROC-AUC near 1.

## Watch out for
- [Wrong metric for imbalanced classes](../../docs/pitfalls.md#wrong-metric-for-imbalanced-classes)
- [Default threshold accepted without thought](../../docs/pitfalls.md#default-threshold-accepted-without-thought)
- [Test set reused for tuning](../../docs/pitfalls.md#test-set-reused-for-tuning)
- [Scores that are too good to be true](../../docs/pitfalls.md#scores-that-are-too-good-to-be-true)
- [Explanations read as causes](../../docs/pitfalls.md#explanations-read-as-causes): check additivity, permutation importance and LIME stability.
- Run `evaluation-skeptic` and `leakage-auditor`, or `review-analysis` for all four.
