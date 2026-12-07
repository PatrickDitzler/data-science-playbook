# When a wrong answer is dangerous: a cautious mushroom classifier

Calling a poisonous mushroom edible is far worse than throwing away an edible one.
This example trains a small neural network to sort mushrooms, sets its cut-off to avoid the dangerous mistake, and then checks why the task scores so well.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How to build a small [neural network](../../../docs/glossary.md#patterns-time-and-text), a model made of layers of simple units, for a table of labels.
- How to set a cautious [threshold](../../../docs/glossary.md#scores-for-predicting-categories): the network calls a mushroom edible only when its poison score is below 0.1.
- Why that score is not [calibrated](../../../docs/glossary.md#scores-for-predicting-categories) (checked against real rates), so 0.1 does not mean a 10% risk.
- How [PCA](../../../docs/glossary.md#patterns-time-and-text), which squeezes many columns into fewer, changes the network's size and accuracy.
- How a one-column rule and a small decision tree show where the answer comes from.

## Result
The network gets all 1,625 test mushrooms right and calls no poisonous one edible, where calling every mushroom edible would let all 783 poisonous ones through.
The reason is the data, not the network: odor alone is right on 98.6% of test mushrooms.
Zero misses in 783 poisonous mushrooms still allows a true miss rate up to about 0.4%.
The split is random, so the same species can sit in the training and test rows, and mushrooms picked in the field may score worse.

## Terms
[neural network](../../../docs/glossary.md#patterns-time-and-text), [threshold](../../../docs/glossary.md#scores-for-predicting-categories), [calibration](../../../docs/glossary.md#scores-for-predicting-categories), [PCA](../../../docs/glossary.md#patterns-time-and-text)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: UCI Mushroom dataset (CC BY 4.0).
  `uv run poe fetch` downloads it.
  A copy is committed in `data/sample/` because the license allows it.
- Template: [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py)

## Run it
```powershell
uv run poe test-notebooks -k mushroom-safety
```
