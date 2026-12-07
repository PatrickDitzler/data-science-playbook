# Four ways to find groups, and how to pick one

Clustering methods each assume a different shape of group, so they can disagree on the same data.
This example runs four of them on two made-up datasets where the right answer is known, then on employee data where it is not.
The [notebook](notebook.ipynb) ends with a table of which method to try first for which kind of data.

## What you'll learn
- How [clustering](../../../docs/glossary.md#patterns-time-and-text), grouping similar rows without a target, works in four ways: k-means, hierarchical (Ward), [Gaussian mixture](../../../docs/glossary.md#patterns-time-and-text), and density ([HDBSCAN](../../../docs/glossary.md#patterns-time-and-text)).
- How the [silhouette score](../../../docs/glossary.md#patterns-time-and-text) measures how well separated the groups are, from -1 to 1.
- How [cluster stability](../../../docs/glossary.md#patterns-time-and-text) checks whether reruns on slightly different rows give the same groups.
- How the [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text) compares two groupings, where 1 is identical and 0 is chance.
- Why you should look at a picture of the groups as well as the scores.

## Result
On the employee data, k-means gives the steadiest groups: stability 0.991 at four groups, against 0.547 for hierarchical clustering.
Reruns on 90% of the rows put almost every employee in the same group.
Its silhouette is only 0.306, so the groups overlap a lot, and the density method finds no dense groups at its default settings.
Read the four groups as slices of one cloud, not as separate kinds of people.

## Terms
[clustering](../../../docs/glossary.md#patterns-time-and-text), [Gaussian mixture](../../../docs/glossary.md#patterns-time-and-text), [HDBSCAN](../../../docs/glossary.md#patterns-time-and-text), [silhouette score](../../../docs/glossary.md#patterns-time-and-text), [cluster stability](../../../docs/glossary.md#patterns-time-and-text), [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text), [stand-in data](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: scikit-learn's `make_blobs` and `make_moons`, then the IBM HR Analytics Employee Attrition sample data (fictional employees).
  The employee data is not shared here.
  Put a copy in `data/raw/` with `uv run poe import-data`.
  Otherwise the notebook uses [stand-in data](../../../docs/glossary.md#data-and-set-up) with the same columns.
- Template: [`templates/05-clustering/compare_clustering.py`](../../../templates/05-clustering/compare_clustering.py)

## Run it
```powershell
uv run poe test-notebooks -k choosing-a-method
```
