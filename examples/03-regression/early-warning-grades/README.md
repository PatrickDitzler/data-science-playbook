# How early can a school flag students at risk?

If a school waits for the final exam to find out who is struggling, it is too late to
help. This example asks how well you can predict a student's final maths grade at three
moments: at enrolment, after the first term and after the second term.

Each model is set beside a rule that needs no model: copy the latest term grade. Once a
term grade is known, that rule does as well as any model here. So the model that matters
is the one at enrolment, and it knows little. You also count how many students who went
on to fail each model would have flagged. Finally, SHAP and LIME (two ways to split a
prediction into the part each input adds) show which inputs a tree model leans on after
the first term.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** UCI Student Performance, mathematics course (CC BY 4.0). `uv run poe fetch`
  downloads it. The licence allows sharing, so a copy is saved in `data/sample/`.
* **Techniques:** cross-validation, a last-grade baseline, a pass-mark flag, checked explanations.
* **Template:** [`templates/03-regression/tabular_regression.py`](../../../templates/03-regression/tabular_regression.py)

To check that it runs, use the small committed sample. Its numbers are not results:

```powershell
uv run poe test-notebooks -k early-warning-grades
```
