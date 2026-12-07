# Which everyday factors go with a high-blood-pressure diagnosis?

This example asks whether body weight, household income, and fried-potato habits go with a high-blood-pressure diagnosis.
It turns coded phone-survey answers from about 300,000 US adults into real values, then fits models with and without age.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How to turn survey codes into real values with a [codebook](../../../docs/glossary.md#data-and-set-up), the guide to what each code means.
- How to choose a cut-off for extreme values from the shape of the data, using the [standard deviation](../../../docs/glossary.md#statistics) (the typical distance from the average) or the [IQR](../../../docs/glossary.md#statistics) (the span of the middle half of the values).
- How to read an [odds ratio](../../../docs/glossary.md#scores-for-predicting-categories) from a [logistic regression](../../../docs/glossary.md#fitting), a model that estimates the chance of a yes or no outcome.
  Odds are the chance of a diagnosis divided by the chance of none.
- How a [confounder](../../../docs/glossary.md#statistics), a third factor linked with both things you compare, can flip a result.
- How to check whether a factor helps prediction with [ROC-AUC](../../../docs/glossary.md#scores-for-predicting-categories), the chance a model ranks a random diagnosed person above a random undiagnosed one.
- How survey weights change a [weighted estimate](../../../docs/glossary.md#statistics), an average where each person counts by how many adults they stand for.

## Result
Once age and sex are in the model, higher income goes with lower odds of a diagnosis.
The odds ratio for the richest group ($200K+) against the poorest (under $10K) is 0.38, where 1 would mean the same odds.
So the richest group has about 38% of the poorest group's odds, with a 95% [confidence interval](../../../docs/glossary.md#statistics) (range of believable values) of 0.36 to 0.40.
Income adds little to prediction once age is known: the test ROC-AUC moves only from 0.763 to 0.769, where 0.5 is a coin flip.

## Terms
[codebook](../../../docs/glossary.md#data-and-set-up), [standard deviation](../../../docs/glossary.md#statistics), [IQR](../../../docs/glossary.md#statistics), [odds ratio](../../../docs/glossary.md#scores-for-predicting-categories), [logistic regression](../../../docs/glossary.md#fitting), [confounder](../../../docs/glossary.md#statistics), [ROC-AUC](../../../docs/glossary.md#scores-for-predicting-categories), [weighted estimate](../../../docs/glossary.md#statistics), [confidence interval](../../../docs/glossary.md#statistics)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: CDC Behavioral Risk Factor Surveillance System (BRFSS) 2021, public domain.
  `uv run poe fetch` downloads it and keeps only the columns used.
  A 20,000-row sample of those columns is saved in `data/sample/`.
- Template: [`templates/02-statistics/survey_recode.py`](../../../templates/02-statistics/survey_recode.py)

## Run it

```powershell
uv run poe test-notebooks -k blood-pressure-survey
```
