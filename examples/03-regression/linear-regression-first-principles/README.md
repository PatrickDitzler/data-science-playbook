# Least squares from first principles: search for the line, then solve for it

What does a computer actually do when it "fits a line"? Seeing it step by step makes
regression less of a black box. Here you predict a penguin's body mass from its flipper
length.

First you search a grid of candidate lines for the smallest sum of squared errors (SSE:
add up each miss, squared). You see the long valley it forms. Then you find the exact line
by solving two equations, and by the covariance shortcut. Then you extend it to four
inputs with the normal equation (the matrix form of the same idea). You check every
result against scikit-learn.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** Palmer penguins (Gorman, Williams and Fraser, 2014; CC0), loaded through
  seaborn by `uv run poe fetch`.
* **Techniques:** a grid search over a cost surface, then the least-squares line solved with NumPy.
* **Library:** `dskit.tabular.ols` (the error total and the valley plots, as unit-tested functions).

To check that it runs, use made-up stand-in data. Its numbers are not results:

```powershell
uv run poe test-notebooks -k linear-regression-first-principles
```
