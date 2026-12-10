# When a wrong answer is dangerous: a cautious mushroom classifier

Calling a poisonous mushroom edible is far worse than throwing away an edible one.
This example trains a small neural network to sort mushrooms, sets its cut-off to avoid the dangerous mistake, and then checks why the task scores so well.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How to build a small neural network, a model made of layers of simple units, for a table of labels.
- How to set a cautious threshold: the network calls a mushroom edible only when its poison score is below 0.1.
- Why that score is not calibrated (checked against real rates), so 0.1 does not mean a 10% risk.
- How PCA, which squeezes many columns into fewer, changes the network's size and accuracy.
- How a one-column rule and a small decision tree show where the answer comes from.

## Result
The threshold of 0.1 is fixed in advance, and every other choice (one-hot or PCA, and the checks below) is made on a validation set carved from the training rows.
The chosen PCA network, scored once on the test set, gets all 1,625 test mushrooms right and calls 0 poisonous ones edible, where calling every mushroom edible would let all 783 poisonous ones through.
The reason is the data, not the network: odor alone is right on 98.5% of validation mushrooms.
Zero misses in 783 poisonous mushrooms still allows a true miss rate up to about 0.4%.
The split is random, so the same species can sit in the training and test rows, and mushrooms picked in the field may score worse.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Mushroom dataset (CC BY 4.0).
  `uv run poe fetch` downloads it.
  A copy is committed in `data/sample/` because the license allows it.
- Template: [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[neural network](../../../docs/glossary.md#patterns-time-and-text), [threshold](../../../docs/glossary.md#scores-for-predicting-categories), [calibration](../../../docs/glossary.md#scores-for-predicting-categories), [PCA](../../../docs/glossary.md#patterns-time-and-text), [validation set](../../../docs/glossary.md#splitting-and-validation)
