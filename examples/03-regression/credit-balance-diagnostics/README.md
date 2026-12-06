# What is linked with a credit-card balance, and what happens when two predictors measure the same thing?

Which customer details go with a higher card balance, and what balance should a lender
expect from a new customer? A regression (a straight-line formula from several inputs to
one outcome) answers both, but only if its checks pass. This example walks through them.

The checks: overlapping predictors (multicollinearity: two inputs that carry the same
information), residuals (actual minus predicted), unusual customers, association sizes,
a validation half and prediction intervals (the likely range for one new customer).

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** `Credit` from the ISLR R package (simulated customers, GPL-2), loaded with
  `statsmodels.datasets.get_rdataset` and filtered to balances above zero. A copy is
  saved in `data/sample/`.
* **Techniques:** least-squares regression, overlap checks, residual plots, prediction intervals.
* **Template:** [`templates/03-regression/ols_diagnostics.py`](../../../templates/03-regression/ols_diagnostics.py)

To check that it runs, use the small committed sample. Its numbers are not results:

```powershell
uv run poe test-notebooks -k credit-balance-diagnostics
```
