# Three simple forecasters and how to choose between them

Which forecast should you trust for the next number, and how do you tell? Simple methods
often do as well as complex ones, and anyone can check them. This example shows how to
test them fairly before you reach for anything fancier.

It compares moving averages, exponential smoothing (a weighted average that favours
recent values) and regression on time against the naive forecast, which repeats the last
value. The regressions are linear, quadratic, and with seasonal dummies (one 0/1 column
per month). They run on airline passenger numbers, first as twelve yearly totals and then
as 144 months.

Each method is scored twice: on the data it was fitted to, then on recent periods it
never saw (a holdout). On the yearly totals the straight trend line wins and the flat
forecasts miss the growth. Month by month, trend plus seasonal dummies on a log scale is
best on average over six one-year-ahead tests. Its lead comes from the three oldest test
years.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** monthly international airline passengers 1949-1960, Box and Jenkins via
  the R `datasets` package (public domain, downloaded by `uv run poe fetch`, a copy
  committed in `data/sample/`).
* **Techniques:** simple baselines, smoothing, trend and season regressions, error measures.
* **Template:** [`templates/07-time-series/forecast_baselines.py`](../../../templates/07-time-series/forecast_baselines.py)

This quick run only checks that the notebook works, on the committed sample.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k forecasting-baselines
```
