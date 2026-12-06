# Which customers will file a claim?

An insurer wants to spot the customers likely to file a claim. Only a quarter of
customers claim, so a model can score high accuracy (share of right answers) while
missing most claimants. This is class imbalance, and the notebook shows how to handle it.

A logistic regression, a standard yes/no model, makes the predictions. The notebook
compares two rebalancing fixes, oversampling and class weights, with simply lowering the
threshold (the probability at or above which a customer is flagged). Lowering the threshold
gives the same trade-off with no refit, so the original model goes forward. On the test
set it catches about three claimants in four (sensitivity 75.2%).

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** a table of 7,232 car-insurance customers with a yes/no `CLAIM` flag. Its
  licence is unclear, so it is not shared. It is a local-only dataset (see
  `docs/data-sources.md`). Without it, the notebook runs on a made-up stand-in with the
  same columns.
* **Techniques:** train/validation/test split, odds ratios, oversampling,
  class weights and threshold moving.
* **Template:** [`templates/04-classification/imbalanced_classification.py`](../../../templates/04-classification/imbalanced_classification.py)

This quick run only checks that the notebook works, on a made-up stand-in.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k insurance-claims-imbalance
```
