# Screening from symptoms: trading precision for recall with class weights

A screen that misses infected people is worse than one that sends a few healthy people for a second test.
The [notebook](notebook.ipynb) asks whether self-reported symptoms can flag likely COVID-19 positives, and what catching more of them costs.
It trains on earlier weeks and tests on the last ones, as a real screen would be used.

## What you'll learn
- Why [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), the share of right answers, misleads when only about 1 test in 19 is positive.
- How to split by date, so the test rows come after the training rows.
- How [class weights](../../../docs/glossary.md#scores-for-predicting-categories), which make a missed positive cost more in training, trade [precision](../../../docs/glossary.md#scores-for-predicting-categories) for [recall](../../../docs/glossary.md#scores-for-predicting-categories).
- How to pick a [threshold](../../../docs/glossary.md#scores-for-predicting-categories), the score at or above which someone is flagged, from what each mistake costs.
- How to compare a small [neural network](../../../docs/glossary.md#patterns-time-and-text) with plain [baselines](../../../docs/glossary.md#splitting-and-validation), such as a lookup table of positive rates.

## Result
Class weights let the network catch 64.2% of positives in the test weeks, against 0.16% without them and none for always saying "negative".
That recall (also called sensitivity) costs precision: only 11.8% of the people it flags are infected, about 1 in 8.
A lookup table of positive rates ranks people equally well (ROC AUC 0.7952 against 0.7953, where 0.5 is guessing), so the network adds nothing.
The data changed over the weeks, and a random split would have shown a far better recall (83.4%).

## Terms
[accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [class weights](../../../docs/glossary.md#scores-for-predicting-categories), [precision](../../../docs/glossary.md#scores-for-predicting-categories), [recall](../../../docs/glossary.md#scores-for-predicting-categories), [threshold](../../../docs/glossary.md#scores-for-predicting-categories), [ROC-AUC](../../../docs/glossary.md#scores-for-predicting-categories), [neural network](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [stand-in data](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: COVID-19 test results with symptoms, published by the Israeli Ministry of Health.
  It is local only and not shared here (see [`docs/data-sources.md`](../../../docs/data-sources.md)).
  Without a local copy, the notebook runs on [stand-in data](../../../docs/glossary.md#data-and-set-up) with the same columns.
- Template: [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py)

## Run it
```powershell
uv run poe test-notebooks -k symptom-screening
```
