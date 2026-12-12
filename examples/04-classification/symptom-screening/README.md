# Screening from symptoms: trading precision for recall with class weights

A screen that misses infected people is worse than one that sends a few healthy people for a second test.
The [notebook](notebook.ipynb) asks whether self-reported symptoms can flag likely COVID-19 positives, and what catching more of them costs.
It trains on earlier weeks and tests on the last ones, as a real screen would be used.
It is a teaching example on tests from spring 2020, not a medical tool.

## What you'll learn
- Why accuracy, the share of right answers, misleads when only about 1 test in 19 is positive.
- How to split by date, so the test rows come after the training rows.
- How class weights, which make a missed positive cost more in training, trade precision for recall.
- How to pick a threshold, the score at or above which someone is flagged, from what each mistake costs.
- How to compare a small neural network with plain baselines, such as a lookup table of positive rates.

## Result
The validation cost selects the unweighted network at a cut-off of 0.10.
The original run displayed test-week summaries before that choice, so treat the result as a retrospective comparison.
It catches 56.3% of positives, and 14.3% of the tests it flags are positive.
With a miss costing as much as 10 false alarms, it costs 9,940, against 12,840 for always saying "negative", which catches none.
On the validation weeks it catches 61.1%, so recall (also called sensitivity) drops on the later weeks, where fewer positives report a symptom.
The screen was chosen for the lowest validation cost (10,640), tied with the class-weighted network at threshold 0.58.
On the validation weeks, class weights raise the network's recall at threshold 0.5 from 0.71% to 70.1%.
That costs precision: only 11.7% of the tests it flags are positive.
On the validation weeks, a lookup table of positive rates ranks people as well as the network (ROC AUC 0.809 against 0.810, where 0.5 is guessing), so the network adds little.
A random split would have shown a far better recall (83.4% on a random hold-out, against 70.1% on the validation weeks).

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: COVID-19 test results with symptoms, published openly by the Israeli Ministry of Health (not shared here).
  It is local only and not shared here (see [`docs/data-sources.md`](../../../docs/data-sources.md)).
  Without a local copy, the notebook runs on stand-in data with the same columns.
- Template: [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [class weights](../../../docs/glossary.md#scores-for-predicting-categories), [precision](../../../docs/glossary.md#scores-for-predicting-categories), [recall](../../../docs/glossary.md#scores-for-predicting-categories), [threshold](../../../docs/glossary.md#scores-for-predicting-categories), [ROC-AUC](../../../docs/glossary.md#scores-for-predicting-categories), [neural network](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [stand-in data](../../../docs/glossary.md#data-and-set-up)
