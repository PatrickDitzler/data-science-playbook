# How far does a bag of words get on movie-review sentiment?

To sort reviews into positive and negative, you may not need a large neural network.
This example sorts 50,000 IMDB reviews with models that count words, and compares them with a pretrained transformer that reads words in order.
It then looks at where the models disagree and which words single predictions rest on, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How to build [Naive Bayes](../../../docs/glossary.md#fitting) by hand: a model that scores each word by how often it shows up in each class.
- How to build a perceptron by hand: a model that learns one weight per word by fixing its mistakes.
- Why Naive Bayes needs [smoothing](../../../docs/glossary.md#patterns-time-and-text): adding one to every word count, so a word seen in only one class does not decide a review alone.
- How to weight words with [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), so words found in almost every review count less, and feed them to a [logistic regression](../../../docs/glossary.md#fitting).
- How to test a [pretrained model](../../../docs/glossary.md#patterns-time-and-text), one someone else already trained, on data it never saw.
- How to explain single predictions with [LIME](../../../docs/glossary.md#fitting), which deletes words at random and watches the prediction move.
- How to check LIME across five [seeds](../../../docs/glossary.md#data-and-set-up) and against the model's own weights.

## Result
**A bag-of-words model gets about 9 in 10 reviews right, and a pretrained transformer does not beat it here.**
TF-IDF plus logistic regression gets 90.4% of the 25,000 test reviews right, against 50% for a coin flip, since half the reviews are positive.
On the same 1,000 test reviews, the DistilBERT transformer scores 89.1% against 90.8% for TF-IDF, so start a review sorter with the cheaper model.
The transformer never saw IMDB reviews and reads only the start of long ones, and the fine-tuning example trains it on 4,000 of them to reach 91.2%.

## Terms
[Naive Bayes](../../../docs/glossary.md#fitting), [smoothing](../../../docs/glossary.md#patterns-time-and-text), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [logistic regression](../../../docs/glossary.md#fitting), [pretrained model and fine-tuning](../../../docs/glossary.md#patterns-time-and-text), [LIME](../../../docs/glossary.md#fitting), [seed](../../../docs/glossary.md#data-and-set-up), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [FAST mode](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Large Movie Review Dataset (Maas et al., 2011, released for research).
  `uv run poe fetch` loads it through Hugging Face `datasets`.
  A 500-review sample is committed in `data/sample/`.
- Template: [`templates/08-nlp/text_classification.py`](../../../templates/08-nlp/text_classification.py)
- Pretrained model: DistilBERT fine-tuned (trained further) on SST-2, a set of movie-review sentences (Apache 2.0 license).
  It downloads on first use (about 270 MB).
  [FAST mode](../../../docs/commands.md#fast-mode) skips the transformer step.

## Run it

```powershell
uv run poe test-notebooks -k movie-review-sentiment
```
