# Where does a city's payroll go?

This example asks how New York City splits its pay between agencies, boroughs, job titles, and fiscal years (the city's budget years), and where overtime piles up.
It summarizes a 300,000-row sample of the city's payroll, then checks the sample against city-wide figures.
You see group summaries only: no single person's record is shown, and names are never downloaded.

## What you'll learn
- How to set each column's data type yourself, so a large table stays small and does not depend on what the reader guesses.
- How to clean text columns, so `"Manhattan "` and `"MANHATTAN"` count as the same group.
- Why the median (the middle value) is a better guide than the mean when a few large values pull the average up.
- How to summarize by group with several named summaries at once, including the standard deviation, the typical distance from the average.
- How to build pivot tables with totals, and find the top rows in each group.
- How to check a sample that is not random against summary figures for the whole city.

## Result
Two agencies take almost half of the city's payroll.
City-wide in fiscal year 2025, teachers get 31.2% of total pay and the Police Department 17.4%, with Fire next at 7.1%.
So any budget question about pay starts with those two agencies.
The sample is ordered by surname, not random: for the ten largest agencies its shares are off by up to 4.1 percentage points, and its median yearly salaries run 5.6% to 7.9% low.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: NYC Open Data, Citywide Payroll Data (Fiscal Year), dataset `k397-673e` (NYC Open Data terms of use).
  `uv run poe fetch` downloads it through the Socrata API, capped at 300,000 rows.
  Rows are ordered by surname, so the sample covers every agency and year, but it is not a random sample.
  The data is not in the repo.
- Template: [`templates/01-data-wrangling/groupby_pivot.py`](../../../templates/01-data-wrangling/groupby_pivot.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[standard deviation](../../../docs/glossary.md#statistics)
