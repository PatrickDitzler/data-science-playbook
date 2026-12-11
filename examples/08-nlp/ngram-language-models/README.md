# Restoring missing words and predicting the next character with n-gram models

The oldest kind of language model guesses the next word by counting what usually comes next in a body of text.
This example trains such counting models on Shakespeare, then uses them to fill deleted words back into plays they never saw and to predict the next character of a line.
Seeing where counting breaks shows why newer models exist, as the [notebook](notebook.ipynb) shows in detail.
This is an optional deep dive: it shows how a method works inside, and you do not need it to use the templates.

## What you'll learn
- How to build n-gram models: an n-gram is a run of n tokens, here words or characters, and the model counts which one follows which.
- Why long histories fail on new text: almost every run of five words appears only once.
- How smoothing with backoff fixes zero counts: add-k gives unseen sequences a small probability, and backoff falls back to a shorter history.
- How to score a language model with perplexity: roughly how many choices it is torn between at each step, so lower is better.
- How to choose settings on a validation set, held-back text, and use the test set only once.

## Result
**Counting rarely restores a deleted word, but it predicts the next character about half the time.**
Of 5,319 deleted words in the test plays, the trigram model with backoff puts back 158 (3.0%), against 51 (1.0%) for always guessing the most common word.
That trigram model was chosen from six on the validation plays, where the next best restored only 5 fewer words of 5,610, so the choice is not firm.
Plain counts of five characters guess the next character right 51.4% of the time on the test plays, out of 98 distinct characters.
Stronger smoothing methods, such as Kneser-Ney, are not tested here, so these scores are a floor for counting models.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: *The Complete Works of William Shakespeare*, Project Gutenberg ebook 100 (public domain in the USA).
  `uv run poe fetch` downloads it and removes the Gutenberg header and license text.
  It is split into training, validation, and test sets by work, so no test line is ever seen in training.
- Template: none, because the part to reuse is the `dskit.nlp.ngram` module.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[token](../../../docs/glossary.md#patterns-time-and-text), [smoothing](../../../docs/glossary.md#patterns-time-and-text), [perplexity](../../../docs/glossary.md#patterns-time-and-text), [validation set](../../../docs/glossary.md#splitting-and-validation), [test set](../../../docs/glossary.md#splitting-and-validation), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
