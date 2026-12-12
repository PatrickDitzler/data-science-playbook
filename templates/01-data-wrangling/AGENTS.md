# 01 Data wrangling

## Use this when
You need to turn messy data into one tidy table before any analysis.
Example: "My survey export has typos in the country column, duplicate replies, and ages like 999."

## Your data needs
- One or more CSV, Parquet, or Excel files you can load with `dskit.data.load_table`.
- Any size: the recipes are tested on a few thousand rows.
- No [target](../../docs/glossary.md#data-and-set-up) (the column you will later predict) is needed. Know which columns identify a row: these are the keys.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Explore one table without changing it | `explore_table` |
   | Survey-style cleaning | `cleaning_pipeline` |
   | Several tables to join | `multi_table_join` |
   | Summaries | `groupby_pivot` |
   | One workbook, many sheets | `excel_multisheet` |

   Recipe notebooks: `missing_data_and_outliers`, `text_columns_and_regex`, `groupby_and_multiindex`, `vectorisation_benchmark`.
2. Run `uv run dskit new 01-data-wrangling/<template> projects/<name>` and fill in `CONFIG`.
3. Check the data's quality first with `dskit.eda.summaries.data_quality` and `missing_table`. For exploration, report coverage and gaps and stop here.
4. Clean with `dskit.wrangle.cleaning`: `clean_column_names`, `dedupe_by_keys`, `consolidate_categories`, `coerce_numeric`, `outlier_bounds`.
5. Join with `dskit.wrangle.merging.chain_merge` and read its log of rows and key matches.
6. Summarize with pandas `groupby().agg()`, then `dskit.wrangle.aggregation`: `pivot_with_totals`, `top_n`.
7. Compare row counts and totals before and after every step.

## A good result looks like
- Every change in row count is explained: how many rows went, and why.
- Joins: the log's `matched_share` is 1.00 at each step, or the gap is explained.
- Sums after a summary agree with sums before it, and a median pivot leaves empty cells blank, not 0.
- Suspicious: a join that multiplies rows, a total that changes, or a column that is suddenly all missing.

## Watch out for
- [Duplicated rows across splits](../../docs/pitfalls.md#duplicated-rows-across-splits) can inflate scores. Keep repeats together and ask before removing any.
- [Target leakage](../../docs/pitfalls.md#target-leakage): do not build columns from the outcome you will later predict.
- [Train/test contamination](../../docs/pitfalls.md#traintest-contamination): filling gaps or capping outliers on all rows is fine for a report, but not on data a model will be tested on.
- Follow `ai/skills/check-data.md` on the result, and also run `ai/agents/leakage-auditor.md` if the table feeds a model.
