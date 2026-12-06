# Can a tiny open language model learn one exact job?

Can a small chat model learn to do one narrow job, in an exact format, cheaply? Out of the
box such models answer in their own words, which a program cannot rely on. This example
checks how far a cheap round of training gets you.

It teaches the small chat model `SmolLM2-135M-Instruct` to answer a movie review with
exactly one line: `sentiment: positive` or `sentiment: negative`. It uses LoRA (low-rank
adaptation): the original weights stay frozen and only a small add-on, the adapter, is
trained. It checks the answer format and accuracy on 200 held-out reviews, before and
after training. A bag-of-words model (TF-IDF word weights plus logistic regression)
trained on the same 1,000 reviews scores 81.0% against the adapter's 82.5%. The gap is
small enough to be chance, so it is a tie.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Results:** [`metrics.json`](metrics.json) (written only by `poe build`)
* **Data:** IMDb Large Movie Review Dataset, Maas et al. (2011), released for research.
  `uv run poe fetch` downloads it with the Hugging Face `datasets` library.
* **Base model:** `HuggingFaceTB/SmolLM2-135M-Instruct` (Apache-2.0, 135M parameters).
  It downloads once into the local Hugging Face cache. Only the LoRA adapter is saved,
  under `data/outputs/lora-sentiment-adapter/`, which git ignores. Nothing is uploaded.
* **Techniques:** LoRA fine-tuning of a small chat model, accuracy with intervals, a baseline.
* **Template:** [`templates/10-model-finetuning/lora_finetune.py`](../../../templates/10-model-finetuning/lora_finetune.py)

You need the optional `finetune` dependency group (`uv sync --all-extras`). Once the base
model is cached, this checks that it runs, on 64 training pairs. Its numbers are not results:

```powershell
uv run poe test-notebooks -k lora-instruction-tuning
```
