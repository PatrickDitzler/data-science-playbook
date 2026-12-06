# Splitting employees into segments for HR programmes

Can a workforce be split into a few groups that each need a different HR programme? If the
groups are real, HR can aim each programme at the right people. If they are not, money
goes to a pattern that is not there.

This notebook groups employees by age, pay, last salary increase and years at the
company. It uses two methods, k-means and Ward hierarchical clustering. It compares the
result with clustering on noise and on shuffled columns (each column mixed up on its own,
so no real links remain).

The four segments are a convenient split, not natural groups: shuffled columns are just as
repeatable. Membership changes a lot if you first take the log of the skewed columns (pay
and years), which shrinks their long tail of large values. One segment mostly restates
the performance rating. The copy used has its leaving column removed, so it cannot rank
segments by retention risk.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** IBM HR Analytics Employee Attrition sample data (fictional employees; also on
  Kaggle as "IBM HR Analytics Employee Attrition & Performance"). Not shared here. Put a
  copy in `data/raw/` with `uv run poe import-data`. Otherwise the notebook uses a
  made-up stand-in with the same columns.
* **Techniques:** scaling, choosing k, k-means, a second method, and checks against noise.
* **Template:** [`templates/05-clustering/segmentation.py`](../../../templates/05-clustering/segmentation.py)

This quick run only checks that the notebook works, on a made-up stand-in.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k workforce-segments
```
