# How far does a bag of words get on movie-review sentiment?

To sort reviews into positive and negative, do you need a large neural network, or does
counting words get you there? The answer decides how much compute, time and explaining
your sorter costs. A bag-of-words model keeps only which words a review uses, not their
order.

This example sorts 50,000 IMDB reviews. It builds Naive Bayes and perceptron classifiers
by hand, then their NLTK and scikit-learn versions, and a TF-IDF logistic regression.
TF-IDF weights words so that ones found in almost every review count less. On the 25,000
test reviews the TF-IDF model gets 90.4% right.

It compares them with a pretrained transformer, a large neural network that reads words
in order. Then it looks at where they disagree. It uses LIME (Local Interpretable
Model-agnostic Explanations) to show which words single predictions rest on.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** Large Movie Review Dataset (Maas et al., 2011, released for research),
  loaded through Hugging Face `datasets` by `uv run poe fetch`. A 500-review sample is
  committed in `data/sample/`. The transformer is DistilBERT fine-tuned (trained further)
  on SST-2, a set of movie-review sentences (Apache 2.0). It downloads on first use
  (about 270 MB) and runs on the CPU.
* **Techniques:** word-count models by hand, logistic regression, a pretrained model, LIME.
* **Template:** [`templates/08-nlp/text_classification.py`](../../../templates/08-nlp/text_classification.py)

This quick run only checks that the notebook works, on the committed sample.
It skips the transformer step, and its numbers are not results:

```powershell
uv run poe test-notebooks -k movie-review-sentiment
```
