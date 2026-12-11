# A hypothesis-testing cookbook: penguins and restaurant tips

This example shows the everyday statistical tests for one question: is a difference real, or could it be luck?
It runs each test on two small public datasets, penguin measurements and restaurant tips, and checks its assumptions before trusting the result.
The [notebook](notebook.ipynb) has every test and the full findings.

## What you'll learn
- How to pick a hypothesis test, a check of whether a difference is bigger than chance alone would usually give, from your question and your data.
- How to read a p-value, how often chance alone would give a gap this big, next to an effect size, how big the gap is.
- How to check a test's assumptions, such as bell-shaped data or equal spread, and when to switch to a rank-based test that assumes less.
- How to run one-sample, two-sample, and paired t-tests, tests for a gap in averages.
- How to test counts, and links between two categories, with chi-square tests.
- How to compare three or more groups with ANOVA (analysis of variance), then compare each pair with Tukey HSD.
- How a bootstrap confidence interval, a range of believable values, shows how far an average could move.
- How the Holm correction keeps the false-alarm rate at 5% when you run many tests.
- How to plan an A/B test, a randomized comparison of two versions: the smallest lift worth catching, the power to catch it, and the sample size that follows.
- Why checking the p-value as data arrives, and stopping at the first small one, raises false alarms far above 5%.

## Result
Diners at this waiter's tables tip a little more than the 15% rule of thumb, but the gap is too small to matter.
The average tip is 16.1% of the bill (p = 0.006), with a 95% bootstrap interval of 15.4% to 16.9%.
The effect size (Cohen's d, the gap in standard deviations) is 0.18, and below 0.2 counts as negligible.
The result is fragile: dropping the 5 most generous tips moves p to 0.0497, only slightly under the 0.05 cut-off.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Palmer penguins (CC0) and restaurant tips (public example data, Bryant and Smith, 1995).
  `uv run poe fetch` loads both through seaborn.
- Templates: [`templates/02-statistics/compare_groups.py`](../../../templates/02-statistics/compare_groups.py), and [`templates/02-statistics/ab_test.py`](../../../templates/02-statistics/ab_test.py) for planning and reading an A/B test
- Read more: [Trustworthy Online Controlled Experiments](https://www.cambridge.org/core/books/trustworthy-online-controlled-experiments/D97B26382EB0EB2DC2019A7A7B518F59) by Kohavi, Tang, and Xu (2020), with notes at [experimentguide.com](https://experimentguide.com/).
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[hypothesis test](../../../docs/glossary.md#statistics), [p-value](../../../docs/glossary.md#statistics), [effect size](../../../docs/glossary.md#statistics), [assumption](../../../docs/glossary.md#statistics), [t-test](../../../docs/glossary.md#statistics), [ANOVA](../../../docs/glossary.md#statistics), [confidence interval](../../../docs/glossary.md#statistics), [Holm correction](../../../docs/glossary.md#statistics), [standard deviation](../../../docs/glossary.md#statistics), [A/B test](../../../docs/glossary.md#statistics), [power and minimum detectable effect](../../../docs/glossary.md#statistics), [peeking](../../../docs/glossary.md#statistics)
