# From a messy candy survey to a model-ready table

This example asks whether a person's candy ratings say anything about who they are, here their gender.
Most of the work is cleaning: it turns a messy public survey into a table a model can use, step by step.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How to fix garbled column names, which come from a file saved with one text encoding and read with another.
- How to group free-text answers, such as 128 spellings of a country, with a short rule.
- How to turn typed ages into bands, with an `unknown` band so you keep the people whose age is missing.
- How to remove duplicates by identifier column, a label unique to each person, instead of matching whole rows.
- How to compare the table before and after each step with a data-quality table.
- How one-hot encoding, one 0/1 column per answer, fits inside a pipeline, a chain of steps fitted on training rows only.
- How to judge a logistic regression, a model that outputs a probability, against a baseline, the simplest possible guess.
- How to read accuracy, the share of guesses that are right, from cross-validation, which trains and scores on different parts of the data in turns.

## Result
Candy ratings alone say a little about gender, but not much.
A logistic regression scores 0.681 accuracy in cross-validation, against 0.636 for always guessing the most common gender.
So it guesses right for about 68% of people, only a few points above that baseline.
With only 462 test rows, the test accuracy of 0.667 is a rough check, so lean on the cross-validation figure.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: the 2017 Candy Hierarchy survey, published openly by its authors for public analysis.
  `uv run poe fetch` downloads it.
  It is not copied into this repo, and the free-text comment columns are dropped on load.
- Template: [`templates/01-data-wrangling/cleaning_pipeline.py`](../../../templates/01-data-wrangling/cleaning_pipeline.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[identifier column](../../../docs/glossary.md#data-and-set-up), [one-hot encoding](../../../docs/glossary.md#fitting), [pipeline](../../../docs/glossary.md#splitting-and-validation), [logistic regression](../../../docs/glossary.md#fitting), [baseline](../../../docs/glossary.md#splitting-and-validation), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [cross-validation](../../../docs/glossary.md#splitting-and-validation)
