# Least squares from first principles: search for the line, then solve for it

This example shows what a computer does when it fits a straight line, by predicting a penguin's body mass from its flipper length.
It searches a grid of candidate lines first, then solves for the exact line, and checks every result against scikit-learn.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How least squares scores a line: by the sum of squared errors (SSE), each miss squared and added up.
- How a grid search finds a nearly best line, and why the errors form a long valley instead of a round bowl.
- How to find the exact line by setting two [derivatives](../../../docs/glossary.md#patterns-time-and-text) (rates of change) to zero and solving two equations.
- How the covariance shortcut gives the same slope: how the two columns move together, divided by how much the input spreads.
- How the normal equation, the matrix form of the same idea, fits an [OLS](../../../docs/glossary.md#scores-for-predicting-numbers) model with four inputs and one [coefficient](../../../docs/glossary.md#scores-for-predicting-numbers) for each.

## Result
The two equations, the covariance shortcut, and scikit-learn all find the same line, and the grid search gets close.
The exact line has slope 50.15 g per mm and intercept -5,872 g, and the best of 40,401 grid lines has an SSE 1.1% above that minimum.
So each extra millimeter of flipper goes with about 50 g more body mass.
With bill size and sex in the model, the flipper slope drops to 38.8 g per mm, because the inputs move together and share the credit.

## Terms
[derivative](../../../docs/glossary.md#patterns-time-and-text), [OLS](../../../docs/glossary.md#scores-for-predicting-numbers), [coefficient](../../../docs/glossary.md#scores-for-predicting-numbers)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Palmer penguins (Gorman, Williams, and Fraser, 2014; CC0), loaded through seaborn by `uv run poe fetch`.
- Template: none, because this example teaches the method.
  For applied regression, use [`templates/03-regression/ols_diagnostics.py`](../../../templates/03-regression/ols_diagnostics.py) or [`tabular_regression.py`](../../../templates/03-regression/tabular_regression.py).
- Library: [`src/dskit/tabular/ols.py`](../../../src/dskit/tabular/ols.py) holds the error total and the valley plots, as unit-tested functions.

## Run it

```powershell
uv run poe test-notebooks -k linear-regression-first-principles
```
