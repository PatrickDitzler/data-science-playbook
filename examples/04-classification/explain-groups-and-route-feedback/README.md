# Explain groups and route feedback

This example uses XGBoost, a model built from many small decision trees, for two jobs.
Part 1 explains employee groups found by k-means and sorts new employees into them, and part 2 sends user messages to the right team.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How to explain [clustering](../../../docs/glossary.md#patterns-time-and-text) groups by training [XGBoost](../../../docs/glossary.md#fitting) to predict them.
- How [SHAP](../../../docs/glossary.md#fitting), which splits each prediction into a push from each column, shows what marks out each group.
- How a pure-noise control shows that a model re-drawing the groups does not prove they are real.
- How to route messages with word features ([TF-IDF](../../../docs/glossary.md#patterns-time-and-text)), scored by [balanced accuracy](../../../docs/glossary.md#scores-for-predicting-categories), the average share of each label found.
- How to choose a cut-off ([threshold](../../../docs/glossary.md#scores-for-predicting-categories)) from what each routing mistake costs.
- How [LIME](../../../docs/glossary.md#fitting), another way to see which inputs push a prediction, shows which words moved a few routings.

## Result
XGBoost puts 98.0% of new employees in the same group as k-means, against 51.7% for always guessing the biggest group.
That does not make the groups real: the same steps on uniform noise give 92.9%.
For routing, logistic regression and XGBoost tie on the newer months, at balanced accuracy 0.757 and 0.752 against 0.500 for always guessing "bug".
The scores cover only issues labeled bug or feature request, so a router in use would also meet messages they do not describe.

## Terms
[clustering](../../../docs/glossary.md#patterns-time-and-text), [XGBoost](../../../docs/glossary.md#fitting), [SHAP](../../../docs/glossary.md#fitting), [LIME](../../../docs/glossary.md#fitting), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [balanced accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [threshold](../../../docs/glossary.md#scores-for-predicting-categories), [stand-in data](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: part 1 uses the IBM HR Analytics Employee Attrition sample data (fictional employees, not shared here).
  Part 2 uses the VS Code issues from [`feedback-themes`](../../08-nlp/feedback-themes) (not shared here).
  License: IBM sample data, and the issue text belongs to its authors and is read under GitHub's Acceptable Use Policies (see [`docs/data-sources.md`](../../../docs/data-sources.md)).
  [FAST mode](../../../docs/commands.md#fast-mode) uses [stand-in data](../../../docs/glossary.md#data-and-set-up).
- Template: [`templates/04-classification/explain_groups.py`](../../../templates/04-classification/explain_groups.py)

## Run it
```powershell
uv run poe test-notebooks -k explain-groups
```
