# 09 Deep learning

This category has no template of its own. The neural-network template for tables is
`04-classification/keras_tabular_classifier`. The worked examples are in
`examples/09-deep-learning`.

## Use this when
You tried a simpler model first, and the data is large or unstructured (images, sound, raw text).
Example: "Recognise which of ten objects is in each small photo."

## Your data needs
- Thousands of labelled examples at least. Images or text usually need tens of thousands, or a pretrained model.
- For tables, a tree model (`04-classification/binary_classification`) usually wins. Use it as the baseline.
- The `deep` extra (`uv sync --inexact --extra deep`).

## Steps
1. Fit the simple baseline first (`04-classification/binary_classification` or `08-nlp/text_classification`).
2. Tables: run `uv run dskit new 04-classification/keras_tabular_classifier projects/<name>` and fill in `CONFIG`.
3. Fix the seed (the number that makes random steps repeat) with `dskit.deep.training.set_seed` so runs repeat. Keep a
   validation split: rows held back from training to show when the model starts memorising.
4. Build with `dskit.deep.keras_tabular.build_dense_classifier`. Train with
   `dskit.deep.training.early_stopping`, which stops once the validation score stops improving.
   Use `balanced_class_weights` for rare classes.
5. Read the learning curves (error per pass over the data) with `dskit.deep.training.plot_history`
   before any score.
6. Score once on the test set. Compare with the baseline in the same table.
7. Images: reuse a trained network's frozen layers as a feature extractor. `transfer-learning` in
   `examples/09-deep-learning` trains its own; in real work load a pretrained `keras.applications` model.

## A good result looks like
- Beats the simple baseline on the test set by more than the gap between repeat runs.
- Training and validation curves stay close, and early stopping ended the training.
- Suspicious: validation loss rising while training loss falls, or scores that change a lot between seeds.

## Watch out for
- [Overfitting](../../docs/pitfalls.md#overfitting)
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model)
- [No baseline](../../docs/pitfalls.md#no-baseline)
- [Result within noise](../../docs/pitfalls.md#result-within-noise): rerun with two or three seeds.
- Run the `fit-auditor` and `evaluation-skeptic` reviewers (`ai/agents/`).
