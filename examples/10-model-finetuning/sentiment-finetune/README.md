# Does training an open model on your own labels beat using one off the shelf?

Training a language model on your own labeled examples takes from minutes on a GPU to half an hour or more on a CPU.
So it pays to know when it helps.
This example fine-tunes the openly published `distilbert-base-uncased` on 4,000 labeled movie reviews and scores it on one fixed set of 1,000 test reviews.
Two rivals are scored on the same set, a ready-made sentiment model and a word-count model, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to [fine-tune](../../../docs/glossary.md#patterns-time-and-text) a [pretrained model](../../../docs/glossary.md#patterns-time-and-text): train a model someone else already trained a little more, on your own task.
- How to choose how many [tokens](../../../docs/glossary.md#patterns-time-and-text), words or pieces of words, the model reads, using the [validation set](../../../docs/glossary.md#splitting-and-validation) only.
- How to compare with a [baseline](../../../docs/glossary.md#splitting-and-validation), a simple model to beat.
  Here it is [TF-IDF](../../../docs/glossary.md#patterns-time-and-text) word weights plus [logistic regression](../../../docs/glossary.md#fitting).
- How to put a [confidence interval](../../../docs/glossary.md#statistics), a range that likely holds the true accuracy, around each score.
- How to test whether two models differ on the same reviews, with McNemar's test and its [p-value](../../../docs/glossary.md#statistics).
- How to explain single predictions with [LIME](../../../docs/glossary.md#fitting), and check whether its word lists stay the same across [seeds](../../../docs/glossary.md#data-and-set-up).

## Result
**Fine-tuning beats a word-count model trained on the same 4,000 reviews, but it only ties one trained on all 25,000.**
The fine-tuned model labels 91.2% of the 1,000 test reviews correctly, against 87.2% for TF-IDF trained on the same 4,000 reviews and 50% for a coin flip.
TF-IDF trained on all 25,000 reviews scores 91.1% in seconds, so with many labels the cheap model catches up.
The model is trained once, with one seed, so the intervals do not show how much the score moves between training runs.

## Terms
[pretrained model and fine-tuning](../../../docs/glossary.md#patterns-time-and-text), [token](../../../docs/glossary.md#patterns-time-and-text), [validation set](../../../docs/glossary.md#splitting-and-validation), [baseline](../../../docs/glossary.md#splitting-and-validation), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [logistic regression](../../../docs/glossary.md#fitting), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [confidence interval](../../../docs/glossary.md#statistics), [p-value](../../../docs/glossary.md#statistics), [LIME](../../../docs/glossary.md#fitting), [seed](../../../docs/glossary.md#data-and-set-up), [CPU / GPU](../../../docs/glossary.md#tools-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: IMDb Large Movie Review Dataset (Maas et al., 2011), released for research.
  `uv run poe fetch` downloads it with the Hugging Face `datasets` library.
- Template: [`templates/10-model-finetuning/finetune_text_classifier.py`](../../../templates/10-model-finetuning/finetune_text_classifier.py)
- Base model: `distilbert/distilbert-base-uncased` (Apache-2.0 license, 67M parameters).
  It downloads once into the local Hugging Face cache.
  The fine-tuned weights are saved under `data/outputs/sentiment-finetune/`, which git ignores.
  Nothing is uploaded.
- Results: [`metrics.json`](metrics.json), written only by `poe build` and read by other notebooks.

## Run it
You need the optional `finetune` dependency group (`uv sync --all-extras`), and the base model must already be in the cache.

```powershell
uv run poe test-notebooks -k sentiment-finetune
```
