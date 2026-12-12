# A loop that improves its own settings (experimental)

This example runs an automated search over a model's settings; it is not a system that makes itself smarter.
It is an experiment, an idea to explore and not a recommended practice.
A proposer suggests one change to the model's settings, the loop trains the model within a fixed budget, and it keeps the change only if the validation score improves.
Every step and its score go in a log, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How a propose, train, score, keep-or-discard loop works, and why it needs a log of every step.
- Why a fixed budget per run shapes what wins: within the budget, a bigger network sees fewer rows.
- Why you report the gain on test rows the loop never saw, next to the gain on the validation rows it chose on.
- How to check a gain against the luck of one training run, with new seeds.
- How the same pattern relates to Andrej Karpathy's [autoresearch](https://github.com/karpathy/autoresearch) project, where an AI agent edits a training script and keeps an edit if the validation score improves.

## Result
**The loop improved accuracy on this test set.**
The random proposer kept 4 of 30 changes.
Its validation accuracy rose by 0.0120, while test accuracy rose by 0.0079, or 79 extra correct answers in 10,000.
The same settings beat the starting ones across three more seeds on those same rows, so the gain on new people remains uncertain.

The validation winner scored 0.8539 on test, against 0.7617 for the majority class and 0.8488 for logistic regression.
That last gap amounts to about five more correct answers per thousand.
The search kept even a change worth one extra correct answer in 2,000 validation rows.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Adult (Census Income) via OpenML (CC BY 4.0), downloaded on first use by `uv run poe fetch --only adult_income`.
- Template: none, because this is an experiment, not a method to reuse as it stands.
  For tuning in real work, start from a plain search with a fixed budget and a test set it never sees.
- A language model can propose changes too: set `USE_LLM = True` in the first cell, with the same settings as the [LLM eval first](../../08-nlp/llm-eval-first/README.md) example.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[hyperparameter and tuning](../../../docs/glossary.md#fitting), [training, validation, and test sets](../../../docs/glossary.md#splitting-and-validation), [neural network and epoch](../../../docs/glossary.md#patterns-time-and-text), [seed](../../../docs/glossary.md#data-and-set-up), [large language model](../../../docs/glossary.md#patterns-time-and-text), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
