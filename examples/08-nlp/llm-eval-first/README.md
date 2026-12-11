# Does a small chat model beat a word-count model at sorting movie reviews?

This example starts with the evaluation, not the prompt.
It fixes 100 labeled movie reviews, a metric, and a bar before any model runs.
Then it scores a small open chat model, `SmolLM2-360M-Instruct`, against the TF-IDF baseline from the [movie-review sentiment](../movie-review-sentiment/README.md) example, and reads every miss, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to build a small evaluation set (eval set): a fixed set of examples with known answers, chosen before any prompt runs.
- How to score a large language model (LLM), a model that answers written instructions, with the same metric and interval as a classic model, on the same items.
- How to count format failures, answers a program cannot read, apart from wrong answers.
- How to do error analysis: read every miss, sort the misses into a few plain groups, and let the biggest group pick the next step.
- How to point the same code at any OpenAI-compatible endpoint, a web address that accepts the same chat requests as OpenAI's API, with three settings.

## Result
**The small chat model does not beat the word-count model: TF-IDF labels 93% of the 100 reviews right, and the chat model 71%.**
The gap is 22 points (95% interval 13 to 31 points), and 7 of the chat model's 100 answers are format failures.
Most of its misses are clear opinions given the wrong label, or mixed reviews, and it leans toward "negative".
So the next step is a larger model on the same 100 reviews, not a better prompt.
If none beats TF-IDF by more than chance, use TF-IDF.
Once you compare several models or prompts on these 100, they act as a [validation set](../../../docs/glossary.md#splitting-and-validation), so score the winner on a fresh set of reviews.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Eval set: [`eval_set.csv`](eval_set.csv), 100 IMDb test reviews of at most 1,200 characters, 50 positive and 50 negative, drawn with a fixed seed.
  The notebook explains the choice and checks that rebuilding it gives the same file.
- Notes on the misses: [`miss_notes.csv`](miss_notes.csv), one row per miss with the group it was sorted into by hand.
- Data: IMDb Large Movie Review Dataset (Maas et al., 2011), released for research.
  `uv run poe fetch` downloads it with the Hugging Face `datasets` library.
- Model: `HuggingFaceTB/SmolLM2-360M-Instruct` (Apache-2.0 license, 360M parameters), run on your own computer with no account or key.
  It downloads once into the local Hugging Face cache.
  FAST mode uses `SmolLM2-135M-Instruct`, a smaller model from the same family, on 20 reviews.
- Another model: set `DSKIT_LLM_BASE_URL`, `DSKIT_LLM_MODEL`, and, if needed, `DSKIT_LLM_API_KEY`, as the notebook's "Use another model" section explains.
- Results: [`metrics.json`](metrics.json), written only by `poe build` with the local model.
- Read more: Hamel Husain's [Your AI product needs evals](https://hamel.dev/blog/posts/evals/) and [field guide](https://hamel.dev/blog/posts/field-guide/), [applied-llms.org](https://applied-llms.org/), and Eugene Yan's [task-specific LLM evals](https://eugeneyan.com/writing/evals/).
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.
  You need the optional `finetune` extra (`uv sync --inexact --extra finetune`).
  A FAST-mode check skips this notebook until both models are in the cache.

## Terms
[LLM and prompt](../../../docs/glossary.md#patterns-time-and-text), [eval set](../../../docs/glossary.md#patterns-time-and-text), [error analysis](../../../docs/glossary.md#patterns-time-and-text), [format failure](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [Wilson interval](../../../docs/glossary.md#statistics), [McNemar's test](../../../docs/glossary.md#statistics), [FAST mode](../../../docs/glossary.md#data-and-set-up)
