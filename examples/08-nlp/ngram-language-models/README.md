# Restoring missing words and predicting the next character with n-gram models

How well can you guess the next word just by counting what usually comes next? That is
the oldest kind of language model, and seeing where it breaks shows why newer models
exist. An n-gram is a run of n words or letters.

This example builds language models that only count which words or letters follow
which, trained on Shakespeare. They fill deleted words back into plays they never saw
and predict the next character of a line. Perplexity scores how surprised a model is by
new text: roughly how many choices it is torn between at each step, so lower is better.
The example shows what add-k smoothing with backoff adds to plain counts. Smoothing
gives unseen sequences a small probability instead of zero. Backoff falls back to a
shorter history when the long one was never seen.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** *The Complete Works of William Shakespeare*, Project Gutenberg ebook 100
  (public domain in the USA). `uv run poe fetch` downloads it and removes the Gutenberg
  header and licence text. It is split into training, validation and test sets by
  work, so no test line is ever seen in training.
* **Techniques:** word and letter n-grams, smoothing, perplexity, settings tuned on held-back text.
* **Template:** none. The part to reuse is `dskit.nlp.ngram`.

This quick run only checks that the notebook works, on made-up stand-in text.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k ngram-language-models
```
