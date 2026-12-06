# When a wrong answer is dangerous: a cautious mushroom classifier

Calling a poisonous mushroom edible is far worse than throwing away an edible one. So
how do you build a classifier that is careful about the dangerous mistake?

A small neural network sorts mushrooms into edible or poisonous. It calls a mushroom
edible only when its score for poison is below 0.1. That cut-off is the decision
threshold. The score is not calibrated (checked against real rates, see
[calibration](../../../docs/glossary.md)), so 0.1 does not mean a 10% risk. On the test
set it gets every mushroom right and calls no poisonous one edible. The notebook then shows
why the task is so easy: odour alone gives the answer. It also tests PCA (principal
component analysis), a way to squeeze many columns into fewer. Does that cost accuracy
or save training time?

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** UCI Mushroom data set (CC BY 4.0). `uv run poe fetch` downloads it. A copy
  is committed in `data/sample/` because the licence allows it.
* **Techniques:** a small Keras network, a safety-first threshold, PCA, and simple
  rules that explain the result.
* **Template:** [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py)

This quick run only checks that the notebook works, with fewer training steps.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k mushroom-safety
```
