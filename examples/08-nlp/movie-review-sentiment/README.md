# How far does a bag of words get on movie-review sentiment?

To sort reviews into positive and negative, you may not need a large neural network.
This example sorts 50,000 IMDB reviews with models that count words, and compares them with a pretrained transformer that reads words in order.
It then looks at where the models disagree and which words single predictions rest on, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to build Naive Bayes by hand: a model that scores each word by how often it shows up in each class.
- How to build a perceptron by hand: a model that learns one weight per word by fixing its mistakes.
- Why Naive Bayes needs smoothing: adding one to every word count, so a word seen in only one class does not decide a review alone.
- How to weight words with TF-IDF, so words found in almost every review count less, and feed them to a logistic regression.
- How to compare models on a validation set and score only the chosen one on the test set.
- How to test a pretrained model, one someone else already trained, without further training on this task.
- How to explain single predictions with LIME, which deletes words at random and watches the prediction move.
- How to check LIME across five seeds and against the model's own weights.

## Result
**A word-count model gets about 9 in 10 reviews right on the official split.**
TF-IDF plus logistic regression scored 90.6% on 5,000 validation reviews and 90.4% on 25,000 test reviews, against 50% for a coin flip.
Exact text repeats across the split include 35 validation reviews and 123 test reviews that match the respective training sets.
The score on entirely new text could differ.

On the same 1,000 validation reviews, DistilBERT scored 89.3% against 89.1% for TF-IDF.
Two extra correct predictions leave the better choice uncertain.
The [fine-tuning example](../../10-model-finetuning/sentiment-finetune/) uses a different comparison on a fixed test sample.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Large Movie Review Dataset (Maas et al., 2011, released for research).
  `uv run poe fetch` loads it through Hugging Face `datasets`.
  A 500-review sample is committed in `data/sample/`.
- Template: [`templates/08-nlp/text_classification.py`](../../../templates/08-nlp/text_classification.py)
- Pretrained model: DistilBERT fine-tuned (trained further) on SST-2, a set of movie-review sentences (Apache 2.0 license).
  It downloads on first use (about 270 MB).
  [FAST mode](../../../docs/commands.md#fast-mode) skips the transformer step.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[Naive Bayes](../../../docs/glossary.md#fitting), [smoothing](../../../docs/glossary.md#patterns-time-and-text), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [logistic regression](../../../docs/glossary.md#fitting), [validation set](../../../docs/glossary.md#splitting-and-validation), [pretrained model and fine-tuning](../../../docs/glossary.md#patterns-time-and-text), [LIME](../../../docs/glossary.md#fitting), [seed](../../../docs/glossary.md#data-and-set-up), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [FAST mode](../../../docs/glossary.md#data-and-set-up)
