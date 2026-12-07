# What do reality-competition winners have in common?

This example asks whether there is a "type" of person who wins *Survivor*, the US reality competition.
It combines the sheets of an Excel workbook covering 41 seasons, and compares winners with all players on age, personality type, and how they won.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How to read every sheet of an Excel workbook, one table per sheet, and tidy all their names in one call.
- How to join sheets, including a left join that keeps every row of the first table even when it finds no match.
- How to store a text category two ways: as a pandas category, or as one 0/1 column per letter, a form of [one-hot encoding](../../../docs/glossary.md#fitting).
- How to group ages into bands with `pd.cut`.
- How a binomial [hypothesis test](../../../docs/glossary.md#statistics) gives a [p-value](../../../docs/glossary.md#statistics): how often chance alone would give a gap this big.
- Why checking many gaps at once, [multiple comparisons](../../../docs/glossary.md#statistics), means one of them could pass by luck.

## Result
No gap between winners and other players is large enough to rule out chance.
The biggest age gap: 39.0% of winners were in their 30s, against 27.9% of all contestants (16 winners where 11.4 were expected).
A binomial test gives p = 0.12, so luck alone would give a gap this big about 12% of the time.
Five age gaps were checked and none passes the usual 0.05 bar, so treat the age pattern as a hint, not a result.

## Terms
[one-hot encoding](../../../docs/glossary.md#fitting), [hypothesis test](../../../docs/glossary.md#statistics), [p-value](../../../docs/glossary.md#statistics), [multiple comparisons](../../../docs/glossary.md#statistics)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: tables from the `survivoR` R package (MIT license), exported to Excel.
  You keep this dataset on your own machine and import it with `uv run poe import-data`.
  It is not in the repo.
- Template: [`templates/01-data-wrangling/excel_multisheet.py`](../../../templates/01-data-wrangling/excel_multisheet.py)

## Run it

```powershell
uv run poe test-notebooks -k reality-show-winners
```
