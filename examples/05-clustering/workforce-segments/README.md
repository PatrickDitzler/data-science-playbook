# Splitting employees into segments for HR programs

HR wants to know whether a workforce splits into a few groups that each need a different program.
This example groups employees by age, pay, last salary increase, and years at the company, and checks whether the groups are clearer than ones cut from data with no groups.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How to put columns on the same scale before clustering, grouping similar rows without a target.
- How to choose the number of groups, k, with an elbow plot and the silhouette score, which measures how well separated the groups are.
- How to compare k-means with a second method, Ward hierarchical clustering.
- How to test the groups against noise and against shuffled columns (each column mixed up on its own, so no real links remain).
- How cluster stability checks whether reruns on slightly different rows give the same groups.

## Result
The four k-means segments are a convenient split, not natural groups.
Their mean silhouette is 0.31, against 0.28 for shuffled columns, and reruns agree almost as well on shuffled columns (0.98) as on the real data (0.99).
Taking the log of the skewed columns first changes many memberships: the two runs agree only at an adjusted Rand index of 0.462, where 1 is identical and 0 is chance.
One segment mostly restates the performance rating, and the data has no column for who left, so it cannot rank segments by retention risk.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: IBM HR Analytics Employee Attrition sample data (fictional employees, also on Kaggle as "IBM HR Analytics Employee Attrition & Performance"; IBM sample data, not shared here).
  It is not shared here.
  Put a copy in `data/raw/` with `uv run poe import-data`.
  Otherwise the notebook uses stand-in data with the same columns.
- Template: [`templates/05-clustering/segmentation.py`](../../../templates/05-clustering/segmentation.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[clustering](../../../docs/glossary.md#patterns-time-and-text), [elbow plot](../../../docs/glossary.md#patterns-time-and-text), [silhouette score](../../../docs/glossary.md#patterns-time-and-text), [cluster stability](../../../docs/glossary.md#patterns-time-and-text), [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text), [stand-in data](../../../docs/glossary.md#data-and-set-up)
