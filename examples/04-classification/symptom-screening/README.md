# Screening from symptoms: trading precision for recall with class weights

A screening test that misses infected people is worse than one that sends a few healthy
people for a second test. Can self-reported symptoms flag likely COVID-19 positives,
and what does catching more of them cost?

A small neural network makes the flags. Only about one test in nineteen is positive, so
a model that always says "negative" already scores high accuracy. The model trains on
earlier weeks and is tested on the last ones, as a real screen would be. Class weights
make the rare positives count more in training. The network then catches more positives
(recall, 64.2% of them), but more of its flags are wrong (precision, the share of flags
that are right, falls to 11.8%). The notebook measures both, and finds that a simple
lookup table ranks people just as well.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** COVID-19 test results with symptoms, published by the Israeli Ministry of
  Health. Local-only: not shared here. Without a local copy, the notebook runs on a
  made-up stand-in with the same columns (see `docs/data-sources.md`).
* **Techniques:** a date-based split, class weights, a cost-based threshold and
  simple baselines.
* **Template:** [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py)

This quick run only checks that the notebook works, on a made-up stand-in.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k symptom-screening
```
