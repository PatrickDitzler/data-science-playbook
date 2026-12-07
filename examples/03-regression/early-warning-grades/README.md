# How early can a school flag students at risk?

This example asks how well a school can predict a student's final math grade at three moments: at enrollment, after the first term, and after the second term.
It sets each model beside a rule that needs no model, copying the latest term grade, and counts how many students who went on to fail each one would flag.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How to compare models with [cross-validation](../../../docs/glossary.md#splitting-and-validation), which trains on part of the data and scores on the rest, in turns.
- Why every model needs a [baseline](../../../docs/glossary.md#splitting-and-validation), the simplest possible guess: here, the training average or the latest term grade.
- How to read [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), the typical size of a miss in grade points.
- How to spot a column that would cause [leakage](../../../docs/glossary.md#splitting-and-validation), information the model would not have in real use.
- How to tune [hyperparameters](../../../docs/glossary.md#fitting), settings you choose before training, with a grid search.
- How to turn a predicted grade into a pass-mark flag, and score the flag with [recall](../../../docs/glossary.md#scores-for-predicting-categories) (the share of failing students it catches) and [precision](../../../docs/glossary.md#scores-for-predicting-categories) (the share of flagged students who do fail).
- How to explain a [gradient boosting](../../../docs/glossary.md#fitting) model, many small decision trees added together, with [SHAP](../../../docs/glossary.md#fitting) and [LIME](../../../docs/glossary.md#fitting), two ways to split a prediction into the part each input adds.

## Result
At enrollment, before any term grade exists, the best model predicts the final grade only a little better than guessing the average.
The tuned SVR (support-vector regression) misses by 4.21 points on the 0-20 scale (test RMSE), against 4.55 for always guessing the training average.
Its flag catches 13 of the 27 test students who went on to fail, so it misses about half.
With only 79 test students, the gain could be chance: its 95% bootstrap interval, from redrawing the test students many times, runs from -0.01 to 0.74 points.

## Terms
[cross-validation](../../../docs/glossary.md#splitting-and-validation), [baseline](../../../docs/glossary.md#splitting-and-validation), [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), [leakage](../../../docs/glossary.md#splitting-and-validation), [hyperparameter](../../../docs/glossary.md#fitting), [recall](../../../docs/glossary.md#scores-for-predicting-categories), [precision](../../../docs/glossary.md#scores-for-predicting-categories), [gradient boosting](../../../docs/glossary.md#fitting), [SHAP](../../../docs/glossary.md#fitting), [LIME](../../../docs/glossary.md#fitting)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Student Performance, mathematics course (Cortez and Silva, 2008, CC BY 4.0).
  `uv run poe fetch` downloads it.
  The license allows sharing, so a copy is saved in `data/sample/`.
- Template: [`templates/03-regression/tabular_regression.py`](../../../templates/03-regression/tabular_regression.py)

## Run it

```powershell
uv run poe test-notebooks -k early-warning-grades
```
