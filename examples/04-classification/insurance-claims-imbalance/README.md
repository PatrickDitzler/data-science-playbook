# Which customers will file a claim?

An insurer wants to spot the customers likely to file a claim, and only about a quarter of them do.
This example shows why accuracy misleads when one outcome is rare, and compares three ways to catch more claimants.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How [class imbalance](../../../docs/glossary.md#data-and-set-up), where one outcome is much rarer than the other, makes [accuracy](../../../docs/glossary.md#scores-for-predicting-categories) (the share of right answers) misleading.
- How to split rows into a [training set](../../../docs/glossary.md#splitting-and-validation) to fit on, a validation set to compare on, and a [test set](../../../docs/glossary.md#splitting-and-validation) used once at the end.
- How to read the [odds ratios](../../../docs/glossary.md#scores-for-predicting-categories) of a [logistic regression](../../../docs/glossary.md#fitting), a standard model for yes or no outcomes.
- How [oversampling](../../../docs/glossary.md#scores-for-predicting-categories), copying the rare cases so the model sees more of them, changes the results.
- How [class weights](../../../docs/glossary.md#scores-for-predicting-categories), which make a missed claimant cost more in training, change the results.
- How lowering the [threshold](../../../docs/glossary.md#scores-for-predicting-categories), the score at or above which a customer is flagged, gives the same trade-off without retraining.

## Result
A logistic regression with a lowered threshold catches about 3 claimants in 4 on the test set.
Its [recall](../../../docs/glossary.md#scores-for-predicting-categories) (also called sensitivity), the share of real claimants it flags, is 75.2%, where a model that always predicts "no claim" catches none.
About half the customers it flags really claim ([precision](../../../docs/glossary.md#scores-for-predicting-categories) 49.0%).
Oversampling and class weights gave the same trade-off on the validation set, so the notebook keeps the original model, which needs no retraining.

## Terms
[class imbalance](../../../docs/glossary.md#data-and-set-up), [training set](../../../docs/glossary.md#splitting-and-validation), [test set](../../../docs/glossary.md#splitting-and-validation), [logistic regression](../../../docs/glossary.md#fitting), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [recall](../../../docs/glossary.md#scores-for-predicting-categories), [precision](../../../docs/glossary.md#scores-for-predicting-categories), [threshold](../../../docs/glossary.md#scores-for-predicting-categories), [odds ratio](../../../docs/glossary.md#scores-for-predicting-categories), [oversampling](../../../docs/glossary.md#scores-for-predicting-categories), [class weights](../../../docs/glossary.md#scores-for-predicting-categories), [stand-in data](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: a table of 7,232 car-insurance customers with a yes/no `CLAIM` flag.
  Its license is unclear, so it is not shared, and it stays local only (see [`docs/data-sources.md`](../../../docs/data-sources.md)).
  Without it, the notebook runs on [stand-in data](../../../docs/glossary.md#data-and-set-up) with the same columns.
- Template: [`templates/04-classification/imbalanced_classification.py`](../../../templates/04-classification/imbalanced_classification.py)

## Run it
```powershell
uv run poe test-notebooks -k insurance-claims-imbalance
```
