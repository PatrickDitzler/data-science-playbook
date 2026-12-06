# A hypothesis-testing cookbook: penguins and restaurant tips

Is this difference real, or could it be luck? It is the most common question in data
work, and getting it wrong means acting on noise or missing something that matters.

This notebook shows the everyday statistical tests for that question. Each one comes
with a p-value (how often luck alone would give a difference this big), an effect
size (how big the difference is), its assumption checks and a plain-English
conclusion. It covers one-sample, two-sample and paired t-tests, chi-square tests for
counts and for links between categories, one-way ANOVA (analysis of variance) with
Tukey HSD, and the rank-based tests to use when the data is not bell-shaped.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** Palmer penguins (CC0) and restaurant tips (Bryant and Smith, 1995), both
  loaded through seaborn by `uv run poe fetch`.
* **Techniques:** choosing a test; t-tests, rank tests, chi-square and ANOVA with effect sizes.
* **Template:** [`templates/02-statistics/compare_groups.py`](../../../templates/02-statistics/compare_groups.py)

To check that it runs, use made-up stand-in data. Its numbers are not results:

```powershell
uv run poe test-notebooks -k hypothesis-testing-cookbook
```
