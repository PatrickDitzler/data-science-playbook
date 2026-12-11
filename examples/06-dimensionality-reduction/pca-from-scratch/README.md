# PCA by hand, and whether one "size" score is worth using for cars

When several columns say nearly the same thing, one combined score could replace them, but only if it does better than one plain column.
This example builds principal component analysis (PCA) step by step, checks it against scikit-learn on penguin measurements, and then tests a "size" score for predicting a car's fuel economy.
The [notebook](notebook.ipynb) has the detail.
This is an optional deep dive: it shows how a method works inside, and you do not need it to use the templates.

## What you'll learn
- How PCA finds the directions in which the data varies most, built from the math with NumPy.
- How to standardize columns into z-scores, so each is measured in standard deviations from its average.
- How the covariance matrix (how columns move together) and its eigenvectors (the new axes) give the components.
- How to check a hand-built method against a library, including components that come back with the opposite sign.
- How to test a combined score in a straight-line regression (OLS) with cross-validation.

## Result
The size score is not better than weight alone at predicting fuel economy.
It explains 69.0% of the spread in mpg (R²), against 69.3% for weight alone and 70.8% for all four car columns.
Each model misses a new car by about 4 mpg (RMSE 4.36, 4.34, and 4.28), against 7.80 for a baseline that always guesses the average.
The gaps are small, so build a combined score only when you need one number for another reason.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Palmer penguins (CC0) and UCI Auto MPG (CC BY 4.0), both loaded through seaborn.
  `uv run poe fetch` downloads them.
- Template: [`templates/06-dimensionality-reduction/embed_and_plot.py`](../../../templates/06-dimensionality-reduction/embed_and_plot.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[PCA](../../../docs/glossary.md#patterns-time-and-text), [standard deviation](../../../docs/glossary.md#statistics), [OLS](../../../docs/glossary.md#scores-for-predicting-numbers), [R²](../../../docs/glossary.md#scores-for-predicting-numbers), [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), [cross-validation](../../../docs/glossary.md#splitting-and-validation)
