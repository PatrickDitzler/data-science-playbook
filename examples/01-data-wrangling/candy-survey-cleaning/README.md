# From a messy candy survey to a model-ready table

Do a person's candy ratings say anything about who they are? Real surveys arrive too
messy to answer that straight away, so most of the work is cleaning.

You clean a public survey step by step. You fix garbled column names, remove
duplicates, group free-text countries and ages, and label missing answers. Then you
test whether candy ratings alone can guess a person's gender. You compare that with
a baseline that always guesses the most common gender. The model only just beats it,
so ratings say little about gender.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** the 2017 Candy Hierarchy survey, published by its authors for anyone to
  analyse. `uv run poe fetch` downloads it. It is not copied into this repo. The
  free-text comment columns are dropped on load. FAST mode uses made-up stand-in data
  with the same messy columns.
* **Techniques:** cleaning names and free text, a data-quality table, one-hot encoding, a baseline.
* **Template:** [`templates/01-data-wrangling/cleaning_pipeline.py`](../../../templates/01-data-wrangling/cleaning_pipeline.py)

To check that it runs, use made-up stand-in data. Its numbers are not results:

```powershell
uv run poe test-notebooks -k candy-survey-cleaning
```
