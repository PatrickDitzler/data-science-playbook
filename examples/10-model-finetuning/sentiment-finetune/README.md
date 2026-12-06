# Does training an open model on your own labels beat using one off the shelf?

Should you train a language model on your own labelled examples, or use one someone else
already trained? Training takes from minutes on a GPU to half an hour or more on a CPU.
So it pays to know when it helps. This example answers that for movie-review sentiment.

It takes the openly published `distilbert-base-uncased` and fine-tunes it: trains the
already-trained model a little more, on 4,000 labelled movie reviews. It scores it on one
fixed set of 1,000 test reviews. Two rivals are scored on the same set: a ready-made
sentiment model and a simple TF-IDF plus logistic-regression model (word counts weighed
into a yes/no answer).

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Results:** [`metrics.json`](metrics.json) (written only by `poe build`, read by other notebooks)
* **Data:** IMDb Large Movie Review Dataset, Maas et al. (2011), released for research.
  `uv run poe fetch` downloads it with the Hugging Face `datasets` library.
* **Base model:** `distilbert/distilbert-base-uncased` (Apache-2.0, 67M parameters).
  It downloads once into the local Hugging Face cache. The fine-tuned weights are saved
  under `data/outputs/sentiment-finetune/`, which git ignores. Nothing is uploaded.
* **Techniques:** fine-tuning with `transformers`, tests against chance, a classical baseline.
* **Template:** [`templates/10-model-finetuning/finetune_text_classifier.py`](../../../templates/10-model-finetuning/finetune_text_classifier.py)

You need the optional `finetune` dependency group (`uv sync --all-extras`). Once the base
model is cached, this checks that it runs, on 64 training reviews. Its numbers are not results:

```powershell
uv run poe test-notebooks -k sentiment-finetune
```
