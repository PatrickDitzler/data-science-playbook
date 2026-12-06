# PCA by hand, and whether one "size" score is worth using for cars

When several columns say nearly the same thing, can one score replace them all? Fewer
numbers are easier to explain and use, but only if the score does better than one plain
column.

Principal component analysis (PCA) sums up many related columns in fewer numbers. This
notebook builds it from the maths: standardise, covariance (how columns move together),
eigendecomposition (finding the new axes), sort, project. It checks each step against
scikit-learn on four penguin measurements. Then it asks if one "size" score predicts a
car's fuel economy better than weight alone. It does not.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** Palmer penguins (CC0) and UCI Auto MPG (CC BY 4.0), both loaded through
  seaborn by `uv run poe fetch`.
* **Techniques:** PCA by hand with NumPy, checked against scikit-learn, then used in a regression.
* **Template:** [`templates/06-dimensionality-reduction/embed_and_plot.py`](../../../templates/06-dimensionality-reduction/embed_and_plot.py)

This quick run only checks that the notebook works, on made-up stand-ins.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k pca-from-scratch
```
