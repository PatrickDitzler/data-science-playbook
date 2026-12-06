# Part-of-speech tagging with a hidden Markov model: why smoothing decides the score

A program that reads text often needs to know which words are nouns, verbs and so on.
Every new text holds words it never saw, and what it guesses for those moves the score a
lot. This example measures how much.

It labels each word with a part-of-speech tag using a hidden Markov model (HMM): a model
that guesses hidden tags from the words it can see. It learns from the Brown corpus, a
large set of hand-tagged text. It compares four ways to turn word counts into
probabilities. It also builds its own Viterbi decoder, the step that picks the best
tags, and checks it against NLTK, a standard Python language toolkit.

The test set is held out by blocks of sentences. Lidstone smoothing adds a small count,
gamma, to every word so unseen words do not get zero chance. Gamma is chosen on a
separate validation part of the training text, never on the test set.

A plain word lookup (most frequent tag, unseen words NOUN) tags 92.5% of test words
right. It beats the best HMM (Lidstone with gamma 0.1, 91.1%). Setting the HMM's unseen
words to NOUN lifts it to 93.6%, above the lookup.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** the Brown corpus with the universal tagset (distributed with NLTK for
  research use), news, editorial and review sections. Get it with `uv run poe fetch`.
* **Techniques:** a hidden Markov model tagger, smoothing for unseen words, a baseline, intervals.
* **Template:** none. The part to reuse is `dskit.nlp.hmm`.

This quick run only checks that the notebook works, on a small made-up tagged corpus.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k hmm-pos-tagging
```
