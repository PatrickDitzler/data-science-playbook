# What is linked with a credit-card balance, and what happens when two predictors measure the same thing?

This example asks which customer details go with a higher card balance, and what balance a lender should expect from a new customer.
It fits a linear regression, a straight-line formula from several inputs to one outcome, and runs the checks that say whether to trust it.
The [notebook](notebook.ipynb) has every check and the full findings.

## What you'll learn
- How to fit an [OLS](../../../docs/glossary.md#scores-for-predicting-numbers) regression, which picks the line with the smallest squared misses, and read each [coefficient](../../../docs/glossary.md#scores-for-predicting-numbers).
- How to spot [multicollinearity](../../../docs/glossary.md#scores-for-predicting-numbers), two inputs that carry the same information, with correlations and the VIF (variance inflation factor).
- How to choose which overlapping input to drop with [cross-validation](../../../docs/glossary.md#splitting-and-validation), which scores each model on rows it did not fit.
- How to compare each model with a [baseline](../../../docs/glossary.md#splitting-and-validation), the simplest possible guess: here, the average balance.
- How to check a model with [residual](../../../docs/glossary.md#scores-for-predicting-numbers) plots, where a residual is the actual value minus the predicted one.
- How to compare the size of each association with standardized coefficients.
- How to check the model on a validation half, and give a prediction interval (the likely range) for one new customer.

## Result
Credit limit and credit rating carry almost the same information, so a model with both cannot tell them apart.
Their correlation is 0.995, and their VIFs are about 160, against a usual cut-off of 5 or 10.
Dropping Rating keeps the cross-validated [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers) (the typical miss) at 11.3 dollars, against 413.6 dollars for always predicting the average balance.
The data is simulated teaching data, so the fit is near-perfect, and real balances vary far more.

## Terms
[OLS](../../../docs/glossary.md#scores-for-predicting-numbers), [coefficient](../../../docs/glossary.md#scores-for-predicting-numbers), [multicollinearity](../../../docs/glossary.md#scores-for-predicting-numbers), [cross-validation](../../../docs/glossary.md#splitting-and-validation), [baseline](../../../docs/glossary.md#splitting-and-validation), [residual](../../../docs/glossary.md#scores-for-predicting-numbers), [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: `Credit` from the ISLR R package (simulated customers, GPL-2).
  It is loaded with `statsmodels.datasets.get_rdataset` and filtered to balances above zero.
  A copy is saved in `data/sample/`.
- Template: [`templates/03-regression/ols_diagnostics.py`](../../../templates/03-regression/ols_diagnostics.py)

## Run it

```powershell
uv run poe test-notebooks -k credit-balance-diagnostics
```
