# How has the LEGO catalogue changed?

Are LEGO sets getting bigger, and what are they made of? The answer is spread across
many linked tables, so this is also practice in joining tables without losing or
doubling rows.

You join (match rows on a shared column) the twelve tables of the Rebrickable LEGO
database. You track how set size changed over the decades, the biggest product lines,
the most-used colours, and how often a minifigure appears in more than one set.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** Rebrickable database downloads (free to use; LEGO is a trademark of the
  LEGO Group). `uv run poe fetch` downloads them. A 500-set subset of all twelve
  tables, which still link up correctly, is saved in `data/sample/lego/`.
* **Techniques:** checking keys before joins, a four-table parts list, rolling sub-themes up.
* **Template:** [`templates/01-data-wrangling/multi_table_join.py`](../../../templates/01-data-wrangling/multi_table_join.py)

To check that it runs, use the small committed sample. Its numbers are not results:

```powershell
uv run poe test-notebooks -k lego-catalogue
```
