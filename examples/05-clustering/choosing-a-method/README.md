# Four ways to find groups, and how to pick one

Does your data split into natural groups, and which method should you trust to find them?
Clustering methods each assume a different shape of group, so they can disagree on the
same data. This example shows how to tell which answer to believe.

It runs k-means, hierarchical (Ward), Gaussian mixture and density (HDBSCAN) clustering on
two made-up datasets, where the right answer is known, and then on employee data. Each
method gets a picture, a silhouette score (how well separated the groups are, from -1 to
1) and a stability score (whether reruns on slightly different rows give the same groups).
It ends with a plain table of which method to try first for which kind of data.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** scikit-learn's `make_blobs` and `make_moons`, then the IBM HR Analytics Employee
  Attrition sample data (fictional employees). The employee data is not shared here. Put a
  copy in `data/raw/` with `uv run poe import-data`. Otherwise the notebook uses
  made-up stand-in data with the same columns.
* **Techniques:** four clustering methods, scored on separation and on stability across refits.
* **Template:** [`templates/05-clustering/compare_clustering.py`](../../../templates/05-clustering/compare_clustering.py)

This quick run only checks that the notebook works, on made-up stand-in data.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k choosing-a-method
```
