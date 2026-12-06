# Explain groups and route feedback

You have split employees into groups: what sets each group apart, and where does a new
hire belong? You have a pile of user messages: which team should each one go to? This
example answers both with XGBoost, a strong model built from many small decision trees.

XGBoost needs an answer column, so it cannot find groups by itself. Part 1 explains and
reuses employee groups found by k-means, a clustering method. SHAP, which splits each
prediction into a push from each column, says what marks out each group. The model
re-draws the groups for 98.0% of new employees, but it does almost as well on pure noise.
So high agreement does not prove the groups are real.

Part 2 sorts VS Code issues into bug reports and feature requests from their words.
Issues with neither label are counted and left out. It compares XGBoost with logistic
regression on the newest six months: they tie, at a balanced accuracy (the average share
of each label found) of about 0.75. LIME, another way to see which inputs push a
prediction, shows which words pushed a few of those routings.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** part 1 uses the IBM HR Analytics Employee Attrition sample data (fictional
  employees; not shared here). Part 2 uses the VS Code issues from
  [`feedback-themes`](../../08-nlp/feedback-themes) (not shared here). FAST mode uses made-up stand-ins.
  Licences: IBM sample data; the issue text belongs to its authors and is read under
  GitHub's Acceptable Use Policies (see [docs/data-sources.md](../../../docs/data-sources.md)).
* **Techniques:** k-means groups, XGBoost, SHAP per group, a
  pure-noise control, word features, a cost-based cut-off and LIME on words.
* **Template:** [`templates/04-classification/explain_groups.py`](../../../templates/04-classification/explain_groups.py)

This quick run only checks that the notebook works, on a made-up stand-in.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k explain-groups
```
