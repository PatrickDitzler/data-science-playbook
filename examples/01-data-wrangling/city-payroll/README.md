# Where does a city's payroll go?

How does a city split its pay between agencies, boroughs, job titles and years, and
where does overtime pile up? Payroll is one of a city's biggest costs, so this is
where budget questions start.

You summarise a 300,000-row sample of New York City's payroll by agency, borough, job
title and fiscal year (the city's budget year). You find which agencies and job titles
log the most overtime. You see group summaries only. No single person's record is
shown, and names are never downloaded.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** NYC Open Data, Citywide Payroll Data (Fiscal Year), dataset `k397-673e`
  (NYC Open Data terms of use). `uv run poe fetch` downloads it through the Socrata
  API, capped at 300,000 rows. Rows are ordered by surname, so the sample covers every
  agency and year. It is not a random sample, where every worker has the same chance
  of being picked. The notebook checks its shares and medians (the middle value)
  against city-wide summary queries. Shares are within a few percentage points, but
  median salaries run 6% to 8% low. The data is not in the repo. FAST mode uses
  made-up stand-in data and skips the city-wide check.
* **Techniques:** column types, text cleaning, group summaries, pivot tables, top-n per group.
* **Template:** [`templates/01-data-wrangling/groupby_pivot.py`](../../../templates/01-data-wrangling/groupby_pivot.py)

To check that it runs, use made-up stand-in data. Its numbers are not results:

```powershell
uv run poe test-notebooks -k city-payroll
```
