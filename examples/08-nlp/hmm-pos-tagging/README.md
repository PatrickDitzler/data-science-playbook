# Part-of-speech tagging with a hidden Markov model: why smoothing decides the score

A program that reads text often needs to know which words are nouns, verbs, and so on.
This example tags each word with a hidden Markov model trained on the Brown corpus, and measures how much the guess for unseen words moves the score.
It compares four ways to turn word counts into probabilities, and builds its own decoder checked against NLTK, as the [notebook](notebook.ipynb) shows in detail.
This is an optional deep dive: it shows how a method works inside, and you do not need it to use the templates.

## What you'll learn
- How a hidden Markov model (HMM) tags words: it treats the tags as hidden and the words as what you can see.
- How smoothing gives words never seen in training a small chance instead of zero.
- How to choose the smoothing strength on a validation set, part of the training text set aside for choices, never on the test set.
- How the Viterbi algorithm finds the most likely sequence of tags, adding logarithms so tiny probabilities do not vanish.
- How to compare with a baseline, a simple method to beat: here, a lookup of each word's most frequent tag.
- How to put a confidence interval, a range that likely holds the true score, on accuracy by resampling blocks of sentences.

## Result
**A plain word lookup beats every HMM until the HMM tags unseen words NOUN.**
The lookup (each word's most frequent training tag, unseen words NOUN) tags 92.5% of test words right, against 91.1% for the best HMM and 26.9% for tagging every word NOUN.
With unseen words set to NOUN, the HMM scores 93.6%, about 1 more word right in 100 than the lookup.
The same order holds on the validation set, where the ranking is made: 94.2% for the NOUN rule, 93.1% for the lookup, and 91.4% for the best HMM.
The test scores confirm it.
The test text is news, editorials, and reviews from the Brown corpus, so other kinds of text may give other scores.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: the Brown corpus with the universal tagset, distributed with NLTK for research use; the notebook uses the news, editorial, and review sections.
  `uv run poe fetch` downloads it.
- Template: none, because the part to reuse is the `dskit.nlp.hmm` helper code.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[smoothing](../../../docs/glossary.md#patterns-time-and-text), [training and validation set](../../../docs/glossary.md#splitting-and-validation), [test set](../../../docs/glossary.md#splitting-and-validation), [baseline](../../../docs/glossary.md#splitting-and-validation), [confidence interval](../../../docs/glossary.md#statistics), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
