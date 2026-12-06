# What do reality-competition winners have in common?

Is there a "type" of person who wins *Survivor*? Fans argue about it every season.
The data lets you check whether winners really differ from everyone else, or whether
the gaps could be luck.

You combine the sheets of an Excel workbook covering 41 *Survivor* seasons. You
compare winners with all players on age, personality type and how they won (unanimous
juries and "perfect games"). No gap is large enough to rule out chance.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** tables from the `survivoR` R package (MIT licence), exported to Excel. You
  keep this dataset on your own machine. Import it with `uv run poe import-data`.
  It is not in the repo. FAST mode uses made-up stand-in data with five of the sheets.
* **Techniques:** reading every sheet, tidy names, joins, binomial tests of whether a gap is luck.
* **Template:** [`templates/01-data-wrangling/excel_multisheet.py`](../../../templates/01-data-wrangling/excel_multisheet.py)

To check that it runs, use made-up stand-in data. Its numbers are not results:

```powershell
uv run poe test-notebooks -k reality-show-winners
```
