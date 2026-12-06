# Who earns over 50K, and where should the line be drawn?

A classifier gives a probability, and you still have to draw the line between yes and
no. Most code quietly uses 0.5. This notebook shows why that line is a choice, and how
to make it on purpose.

A model predicts from 1994 census data whether a person earns over 50K. The decision
threshold is the probability at or above which it says yes. At 0.5, the logistic model finds
about six high earners in ten (recall 0.599). A threshold chosen for recall finds more
than 8 in 10 on the test set. Along the way, the usual scores (precision, recall, F1)
are rebuilt from scratch and checked against scikit-learn. Last, SHAP and LIME, two ways
to split a prediction into the part each input plays, show what moves the model's
predictions on test people.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** UCI Adult (Census Income) via OpenML (CC BY 4.0). `uv run poe fetch`
  downloads it. A 2,000-row sample is committed in `data/sample/`.
* **Techniques:** threshold choice on out-of-fold predictions, metrics rebuilt
  from scratch, SHAP and LIME.
* **Template:** [`templates/04-classification/binary_classification.py`](../../../templates/04-classification/binary_classification.py)

This quick run only checks that the notebook works, on the committed sample.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k income-threshold
```
