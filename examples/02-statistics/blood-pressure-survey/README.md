# Which everyday factors go with a high-blood-pressure diagnosis?

Do body weight, household income and fried-potato habits go with a
high-blood-pressure diagnosis? A phone survey can ask all three in seconds, so the
answer tells a health campaign whom to reach first.

You look at these links in about 300,000 US adults. First you turn coded survey
answers into real values using the survey's codebook, the guide to what each code
means.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** CDC Behavioral Risk Factor Surveillance System 2021 (public domain).
  `uv run poe fetch` downloads it and keeps only the columns used. A 20,000-row sample
  of those columns is saved in `data/sample/`.
* **Techniques:** recoding, outlier cut-offs, logistic regression odds ratios adjusted for age.
* **Main result:** once age and sex are in the model, the odds of a diagnosis fall
  steadily as income rises. Odds are the chance of a diagnosis divided by the chance
  of none. The odds ratio is 0.38 at $200K+ against < $10K: the richest group has
  about 38% of the odds of the poorest. But income adds little to prediction once age
  is known. Test ROC AUC (how often the model ranks a diagnosed person above an
  undiagnosed one) is 0.763 without it and 0.769 with it.
* **Template:** [`templates/02-statistics/survey_recode.py`](../../../templates/02-statistics/survey_recode.py)

To check that it runs, use the small committed sample. Its numbers are not results:

```powershell
uv run poe test-notebooks -k blood-pressure-survey
```
