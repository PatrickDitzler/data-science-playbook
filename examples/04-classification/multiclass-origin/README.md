# Where was this car made? Reading a multiclass score

This short example predicts whether a car came from the USA, Japan, or Europe, from its size and fuel economy.
It is about how to read the scores when one class is much bigger than the others.
The [notebook](notebook.ipynb) compares accuracy, the macro average, and the weighted average.

## What you'll learn
- How to score a model that picks one of three or more classes, one class at a time.
- What the macro average (every class counts the same) and the weighted average (each class counts by its size) tell you.
- Why the weighted recall always equals accuracy, so it cannot show a weak small class.
- How to read a confusion matrix and list the most common mix-ups.
- How to score a small dataset with out-of-fold predictions, so every row is predicted by a model that did not train on it.

## Result
**Accuracy and the weighted average hide how the smaller classes do; the macro average shows it.**
Always saying "usa" scores 0.626 accuracy but only 0.333 macro recall.
A random forest labels 0.847 of the cars correctly, with a macro recall of 0.784.
It finds 0.924 of the US cars but only 0.643 of the European ones, and the most common mix-up is a European car labeled Japanese (14 cars).

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Auto MPG, 398 cars from 1970 to 1982, via seaborn (CC BY 4.0).
  `uv run poe fetch` downloads it.
- Template: [`templates/04-classification/multiclass_classification.py`](../../../templates/04-classification/multiclass_classification.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [per-class recall](../../../docs/glossary.md#scores-for-predicting-categories), [macro and weighted average](../../../docs/glossary.md#scores-for-predicting-categories), [confusion matrix](../../../docs/glossary.md#scores-for-predicting-categories), [baseline](../../../docs/glossary.md#splitting-and-validation), [out-of-fold predictions](../../../docs/glossary.md#splitting-and-validation), [FAST mode](../../../docs/glossary.md#data-and-set-up)
