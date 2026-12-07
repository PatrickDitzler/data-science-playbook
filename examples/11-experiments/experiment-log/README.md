# Many tries on one problem, and what the best score hides

This example makes 37 tries at predicting whether a person's income is over $50,000, and logs every one.
It starts with the simplest baseline, changes one thing per try, chooses on validation data, and scores the chosen try on the test data once.
It then measures how much choosing the best of many tries flatters its validation score, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to run tries in the order of Andrej Karpathy's [A Recipe for Training Neural Networks](https://karpathy.github.io/2019/04/25/recipe/): baselines, a model that fits, rein it in, then tune.
- How to keep an experiment log: every try, what changed, and its score, including the tries that did worse.
- Why you choose on validation data and score on test data once.
- Why the best of many validation scores is too optimistic, measured on 500 fresh validation sets.
- Why tries that are near copies of each other flatter less than tries of different kinds.

## Result
**Choosing flatters the score, and most of the gain came from the first few tries.**
Gradient boosting with default settings gets 0.8730 of 1,000 validation people right, and the best of 30 random settings gets 0.8750.
The chosen try gets 0.8708 on 10,000 test people, and another try does better there.
Over 500 fresh validation sets, choosing from all 37 tries flatters the winner by 0.0061 on average, against 0.0001 with no choice.
If the 37 tries had been equally good with independent luck, the flattery would have been 0.0221.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Adult (Census Income) via OpenML (CC BY 4.0), downloaded on first use by `uv run poe fetch --only adult_income`.
- Templates: `11-experiments/experiment_log` (log tries and test once) and `11-experiments/tune_a_model` (tune one model with a fixed budget).
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[experiment log and optimism](../../../docs/glossary.md#splitting-and-validation), [training, validation, and test sets](../../../docs/glossary.md#splitting-and-validation), [baseline](../../../docs/glossary.md#splitting-and-validation), [random search](../../../docs/glossary.md#fitting), [hyperparameter and tuning](../../../docs/glossary.md#fitting), [overfitting](../../../docs/glossary.md#fitting), [gradient boosting](../../../docs/glossary.md#fitting), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
