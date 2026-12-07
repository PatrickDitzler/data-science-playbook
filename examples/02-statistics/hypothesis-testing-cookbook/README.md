# A hypothesis-testing cookbook: penguins and restaurant tips

This example shows the everyday statistical tests for one question: is a difference real, or could it be luck?
It runs each test on two small public datasets, penguin measurements and restaurant tips, and checks its assumptions before trusting the result.
The [notebook](notebook.ipynb) has every test and the full findings.

## What you'll learn
- How to pick a [hypothesis test](../../../docs/glossary.md#statistics), a check of whether a difference is bigger than chance alone would usually give, from your question and your data.
- How to read a [p-value](../../../docs/glossary.md#statistics), how often chance alone would give a gap this big, next to an [effect size](../../../docs/glossary.md#statistics), how big the gap is.
- How to check a test's [assumptions](../../../docs/glossary.md#statistics), such as bell-shaped data or equal spread, and when to switch to a rank-based test that assumes less.
- How to run one-sample, two-sample, and paired [t-tests](../../../docs/glossary.md#statistics), tests for a gap in averages.
- How to test counts, and links between two categories, with chi-square tests.
- How to compare three or more groups with [ANOVA](../../../docs/glossary.md#statistics) (analysis of variance), then compare each pair with Tukey HSD.
- How a bootstrap [confidence interval](../../../docs/glossary.md#statistics), a range of believable values, shows how far an average could move.
- How the [Holm correction](../../../docs/glossary.md#statistics) keeps the false-alarm rate at 5% when you run many tests.

## Result
Diners at this waiter's tables tip a little more than the 15% rule of thumb, but the gap is too small to matter.
The average tip is 16.1% of the bill (p = 0.006), with a 95% bootstrap interval of 15.3% to 16.9%.
The effect size (Cohen's d, the gap in [standard deviations](../../../docs/glossary.md#statistics)) is 0.18, and below 0.2 counts as negligible.
The result is fragile: dropping the 5 most generous tips moves p to 0.0497, only slightly under the 0.05 cut-off.

## Terms
[hypothesis test](../../../docs/glossary.md#statistics), [p-value](../../../docs/glossary.md#statistics), [effect size](../../../docs/glossary.md#statistics), [assumption](../../../docs/glossary.md#statistics), [t-test](../../../docs/glossary.md#statistics), [ANOVA](../../../docs/glossary.md#statistics), [confidence interval](../../../docs/glossary.md#statistics), [Holm correction](../../../docs/glossary.md#statistics), [standard deviation](../../../docs/glossary.md#statistics)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Palmer penguins (CC0) and restaurant tips (public example data, Bryant and Smith, 1995).
  `uv run poe fetch` loads both through seaborn.
- Template: [`templates/02-statistics/compare_groups.py`](../../../templates/02-statistics/compare_groups.py)

## Run it

```powershell
uv run poe test-notebooks -k hypothesis-testing-cookbook
```
