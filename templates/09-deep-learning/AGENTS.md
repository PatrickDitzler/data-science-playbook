# 09 Deep learning

Template here: `physics_informed_network` (few measurements plus a known equation). The
neural-network template for tables is `04-classification/keras_tabular_classifier`.
Worked examples: `examples/09-deep-learning`.

## Use this when
You tried a simpler model first, and the data is large or unstructured (images, sound, raw text).
Or you have few measurements over time and trust the equation they follow (a PINN).
Example: "Recognise which of ten objects is in each small photo."

## Your data needs
- Images or text: tens of thousands of labelled examples, or a pretrained model.
- Tables: a tree model (`04-classification/binary_classification`) usually wins. Use it as the baseline.
- PINN: one time column, one value column, and an equation written as a Python function.
- The `deep` extra for Keras, or the `transformers` extra for PyTorch and the PINN.

## Steps
1. Fit the simple baseline first (`04-classification/binary_classification`, or a curve fit for a PINN).
2. Tables: `uv run dskit new 04-classification/keras_tabular_classifier projects/<name>`, fill in `CONFIG`.
3. Fix the seed with `dskit.deep.training.set_seed`. Keep a validation split, rows held back from training.
4. Train with `dskit.deep.training.early_stopping`. Read the learning curves
   (`dskit.deep.training.plot_history`) before any score. Score once on the test set.
5. Images: reuse a trained network's frozen layers (`transfer-learning` example).
6. PINN: `uv run dskit new 09-deep-learning/physics_informed_network projects/<name>`. Write
   your equation, hold back the last measurements, and try two or three physics weights.

## A good result looks like
- Beats the simple baseline by more than the gap between repeat runs.
- Training and validation curves stay close, and early stopping ended the training.
- PINN: beats a plain network on held-back measurements, and stays steady across weights and seeds.
- Suspicious: validation loss rising while training loss falls, or scores that change a lot between seeds.

## Watch out for
- [Overfitting](../../docs/pitfalls.md#overfitting)
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model)
- [No baseline](../../docs/pitfalls.md#no-baseline)
- [Result within noise](../../docs/pitfalls.md#result-within-noise): rerun with two or three seeds.
- [A physics-informed model with no simple check](../../docs/pitfalls.md#a-physics-informed-model-with-no-simple-check)
- Run the `fit-auditor` and `evaluation-skeptic` reviewers (`ai/agents/`).
