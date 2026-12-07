# Can a tiny open language model learn one exact job?

Small chat models answer in their own words, which a program cannot rely on.
This example teaches the small chat model `SmolLM2-135M-Instruct` to answer a movie review with exactly one line: `sentiment: positive` or `sentiment: negative`.
It checks the answer format and accuracy on 200 reviews the model never saw, before and after training, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to train a [LoRA adapter](../../../docs/glossary.md#patterns-time-and-text): a small add-on that learns a new job while the original model stays unchanged.
- How to wrap training pairs in the model's own chat template, so it trains on the layout it will see in use.
- How to score generated text twice: once for the exact format, and once for the right answer.
- How to put a [confidence interval](../../../docs/glossary.md#statistics), a range that likely holds the true accuracy, around a score from 200 reviews.
- How to compare with a [baseline](../../../docs/glossary.md#splitting-and-validation), a simple model to beat.
  Here it is [TF-IDF](../../../docs/glossary.md#patterns-time-and-text) word weights plus [logistic regression](../../../docs/glossary.md#fitting), a word-count model.
- How to save and reload only the adapter, not a second copy of the model.

## Result
**After a cheap round of LoRA training, the model answers in the exact format every time, but it is no more accurate than a simple word-count model.**
On 200 reviews it never saw, 100% of answers are in the format (0% before), and 82.5% are right (70.5% before, and 50% for always guessing one label).
TF-IDF plus logistic regression, trained on the same 1,000 reviews, scores 81.0%, and the 1.5-point gap could be chance.
The adapter was trained once, with one seed, so the intervals do not show how much the score moves between training runs.

## Terms
[LoRA adapter](../../../docs/glossary.md#patterns-time-and-text), [pretrained model and fine-tuning](../../../docs/glossary.md#patterns-time-and-text), [confidence interval](../../../docs/glossary.md#statistics), [baseline](../../../docs/glossary.md#splitting-and-validation), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [logistic regression](../../../docs/glossary.md#fitting), [seed](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: IMDb Large Movie Review Dataset (Maas et al., 2011), released for research.
  `uv run poe fetch` downloads it with the Hugging Face `datasets` library.
- Template: [`templates/10-model-finetuning/lora_finetune.py`](../../../templates/10-model-finetuning/lora_finetune.py)
- Base model: `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0 license, 135M parameters).
  It downloads once into the local Hugging Face cache.
  Only the LoRA adapter is saved, under `data/outputs/lora-sentiment-adapter/`, which git ignores.
  Nothing is uploaded.
- Results: [`metrics.json`](metrics.json), written only by `poe build`.

## Run it
You need the optional `finetune` dependency group (`uv sync --all-extras`), and the base model must already be in the cache.

```powershell
uv run poe test-notebooks -k lora-instruction-tuning
```
