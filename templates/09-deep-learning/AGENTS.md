# 09 Deep learning

## Use this when
You tried a simpler model first, and the data is large or unstructured (images, sound, raw text), or you want rows a network rebuilds badly.
Or you have few measurements over time and trust the equation they follow (a [PINN](../../docs/glossary.md#patterns-time-and-text)).
Example: "Recognize which of ten objects is in each small photo."

## Your data needs
- Images or text: tens of thousands of labeled examples, or a [pretrained model](../../docs/glossary.md#patterns-time-and-text).
- Tables: a tree model (`04-classification/binary_classification`) usually wins, so use it as the baseline.
- PINN: one time column, one value column, and an equation written as a Python function.
- The `deep` extra for Keras, or the `transformers` extra for PyTorch and the PINN.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | A neural network on a table | `04-classification/keras_tabular_classifier` |
   | Sort images into classes | `09-deep-learning/image_classifier` |
   | Flag unusual rows with no labels | `09-deep-learning/autoencoder_anomalies` |
   | Few measurements plus a known equation | `09-deep-learning/physics_informed_network` |
2. Fit the simple baseline first (`04-classification/binary_classification`, or a curve fit for a PINN), then run `uv run dskit new <category>/<template> projects/<name>` and fill in `CONFIG`.
3. Fix the [seed](../../docs/glossary.md#data-and-set-up) with `dskit.deep.training.set_seed`, and keep a [validation](../../docs/glossary.md#splitting-and-validation) split, rows held back from training.
4. Train with `dskit.deep.training.early_stopping`, read the learning curves (`dskit.deep.training.plot_history`) before any score, then score once on the test set.
5. Images: reuse a pretrained network's frozen layers and beat a pixel baseline; anomalies: beat PCA and an isolation forest on a small labeled set.
6. PINN: write your equation, hold back the last measurements, and try two or three physics weights.

## A good result looks like
- Beats the simple baseline by more than the gap between repeat runs.
- Training and validation curves stay close, and [early stopping](../../docs/glossary.md#fitting) ended the training.
- PINN: beats a plain network on held-back measurements, and stays steady across weights and seeds.
- Suspicious: validation loss rising while training loss falls, or scores that change a lot between seeds.

## Watch out for
- [Overfitting](../../docs/pitfalls.md#overfitting)
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model)
- [No baseline](../../docs/pitfalls.md#no-baseline)
- [Result within noise](../../docs/pitfalls.md#result-within-noise): rerun with two or three seeds.
- [A physics-informed model with no simple check](../../docs/pitfalls.md#a-physics-informed-model-with-no-simple-check)
- Run the `fit-auditor` and `evaluation-skeptic` reviewers (`ai/agents/`).
