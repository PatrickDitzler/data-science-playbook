# Which everyday factors go with reports of high or borderline blood pressure?

This example compares body weight, household income, and fried-potato habits with reports of high or borderline blood pressure.
The outcome includes elevated readings and excludes reports confined to pregnancy.
It turns coded phone-survey answers from about 300,000 US adults into real values, then fits models with and without age.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How to turn survey codes into real values with a codebook, the guide to what each code means.
- How to choose a cut-off for extreme values from the shape of the data, using the standard deviation (the typical distance from the average) or the IQR (the span of the middle half of the values).
- How to read an odds ratio from a logistic regression, a model that estimates the chance of a yes or no outcome.
  Odds are the chance of a positive answer divided by the chance of a negative one.
- How to spot a possible confounder, a third factor linked with both things you compare.
- How to check prediction with ROC-AUC, the chance a model ranks a random positive answer above a random negative one.
- How survey weights change a weighted estimate, an average where each person counts by how many adults they stand for.

## Result
Among 304,632 respondents, higher income goes with lower odds of reporting high or borderline blood pressure after accounting for age, sex, weight, and fried-potato habits.
The $200K+ group has about 38% of the odds of the group earning under $10K.
The odds ratio is 0.38, with a 95% confidence interval (range of plausible values) of 0.36 to 0.40.
The model ignores survey weights and how the survey picked people, so the interval may misstate uncertainty.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2021, public domain.
  `uv run poe fetch` downloads it and keeps only the columns used.
  A 20,000-row sample of those columns is saved in `data/sample/`.
- Template: [`templates/02-statistics/survey_recode.py`](../../../templates/02-statistics/survey_recode.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[codebook](../../../docs/glossary.md#data-and-set-up), [standard deviation](../../../docs/glossary.md#statistics), [IQR](../../../docs/glossary.md#statistics), [odds ratio](../../../docs/glossary.md#scores-for-predicting-categories), [logistic regression](../../../docs/glossary.md#fitting), [confounder](../../../docs/glossary.md#statistics), [ROC-AUC](../../../docs/glossary.md#scores-for-predicting-categories), [weighted estimate](../../../docs/glossary.md#statistics), [confidence interval](../../../docs/glossary.md#statistics)
