# Transfer learning to classes the network has never seen

This example asks whether a network trained on some kinds of object can help you recognize kinds it has never seen.
It trains a small image network on seven CIFAR-10 classes, freezes its image-reading layers, and trains a new small classifier on top for all ten classes.
Two baselines and a seed check test whether the help is real, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How transfer learning reuses what a trained neural network learned for a new task.
- How to cut a frozen feature extractor, layers whose weights no longer change, out of a trained convolutional neural network (CNN), a network built for images.
- How to train a new classification head, a few new layers on top of the stored features.
- How early stopping and dropout guard against overfitting, where a model memorizes its training images and does worse on new ones.
- How to test the gain against baselines, simple models to beat: raw pixels and an untrained extractor.
- How to read per-class recall, the share of a class's images labeled correctly.

## Result
**Features borrowed from a seven-class network carry most of the score on all ten classes.**
The new head labels 71.9% of test images correctly, against 59.8% on an untrained extractor, 41.7% on raw pixels, and 10% for guessing at random.
Transfer helps the three unseen classes about as much as the seven seen ones: over three seeds, the gain averages 0.107 on unseen classes and 0.123 on seen ones.
With only three unseen classes, a gap like that is common by chance, so the two groups cannot be told apart.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: CIFAR-10 (Krizhevsky, 2009) via `keras.datasets.cifar10`, downloaded on first use by `uv run poe fetch` (released for research by its author; not shared here).
- Template: `09-deep-learning/image_classifier`.
  The example trains its own base network, so it can control which classes that network saw.
  The template does what you do in real work: it loads a network pretrained on ImageNet, a large set of labeled photos, from `keras.applications` and reuses it the same way.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[neural network and epoch](../../../docs/glossary.md#patterns-time-and-text), [pretrained model and fine-tuning](../../../docs/glossary.md#patterns-time-and-text), [early stopping](../../../docs/glossary.md#fitting), [overfitting](../../../docs/glossary.md#fitting), [baseline](../../../docs/glossary.md#splitting-and-validation), [accuracy and recall](../../../docs/glossary.md#scores-for-predicting-categories), [seed](../../../docs/glossary.md#data-and-set-up), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
