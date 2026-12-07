# Who earns over 50K, and where should the line be drawn?

A model that predicts yes or no gives a probability, and you still have to pick the line between yes and no.
This example predicts from 1994 census data whether a person earns over 50K, and shows how to choose that line on purpose instead of using 0.5.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How to pick a threshold, the probability at or above which the model says yes, from what each kind of mistake costs.
- How to choose it on out-of-fold predictions, each made by a model that never saw that row, so the test set stays untouched.
- How precision, recall, and F1 are counted, by rebuilding them from scratch and checking them against scikit-learn.
- How to compare models with cross-validation, which scores each model on several splits of the training rows.
- How SHAP and LIME, two ways to split a prediction into the part each input plays, show what moves the model.

## Result
A threshold chosen for recall finds more than 8 in 10 high earners on the test set, against about 6 in 10 at the default 0.5.
A logistic regression reaches recall 0.850 at a threshold of 0.25, against 0.599 at 0.5, and always predicting "50K or less" finds none.
The price is precision, which falls from 0.730 to 0.562, so only a little over half the people it flags really earn over 50K.
The data is an unweighted 1994 sample, with 50K in 1994 dollars, so it does not describe today's workers.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Adult (Census Income) via OpenML (CC BY 4.0).
  `uv run poe fetch` downloads it.
  A 2,000-row sample is committed in `data/sample/`.
- Model card: [`model_card.md`](model_card.md), what the model is for, how well it does, and its limits.
- Template: [`templates/04-classification/binary_classification.py`](../../../templates/04-classification/binary_classification.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[threshold](../../../docs/glossary.md#scores-for-predicting-categories), [out-of-fold predictions](../../../docs/glossary.md#splitting-and-validation), [cross-validation](../../../docs/glossary.md#splitting-and-validation), [precision](../../../docs/glossary.md#scores-for-predicting-categories), [recall](../../../docs/glossary.md#scores-for-predicting-categories), [F1](../../../docs/glossary.md#scores-for-predicting-categories), [SHAP](../../../docs/glossary.md#fitting), [LIME](../../../docs/glossary.md#fitting)
