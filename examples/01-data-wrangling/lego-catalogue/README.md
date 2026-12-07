# How has the LEGO catalog changed?

This example asks whether LEGO sets are getting bigger, and what they are made of.
It joins the twelve linked tables of the Rebrickable LEGO database to track set size by decade, the biggest product lines, the most-used colors, and how often a minifigure comes in more than one set.
The [notebook](notebook.ipynb) has every step and the full findings.

## What you'll learn
- How to join two tables, matching rows on a shared column, without losing or doubling rows.
- How to check the keys before a join: the share of rows that find a match, and whether the key in the second table is unique.
- How to build a parts list from four tables, filtering first and joining second so a query only touches the rows it needs.
- How to roll sub-themes up to their top-level theme, to get one count per product line.
- Why the median describes a typical set better than the mean when the sizes have a skew, a long tail of a few huge sets.

## Result
LEGO sets have grown since the 1980s.
Among sets with parts, the median set has 113 parts in the 2020s, against 62 in the 2010s and 32 in the 1980s.
So a typical 2020s set has 1.8 times the parts of a 2010s one.
The 2020s cover only six years of the download, and sets with no parts listed (books, gear, bundles) are left out.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Rebrickable database downloads (free to use; LEGO is a trademark of the LEGO Group).
  `uv run poe fetch` downloads them.
  A 500-set subset of all twelve tables, which still link up correctly, is saved in `data/sample/lego/`.
- Template: [`templates/01-data-wrangling/multi_table_join.py`](../../../templates/01-data-wrangling/multi_table_join.py)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[skew](../../../docs/glossary.md#statistics)
