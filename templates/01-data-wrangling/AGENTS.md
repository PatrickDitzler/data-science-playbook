# 01 Data wrangling

## Use this when
You need to turn messy data into one tidy table before any analysis.
Example: "My survey export has typos in the country column, duplicate replies and ages like 999."

## Your data needs
- One or more CSV or Excel files you can load with `dskit.data.load_table`.
- Any size. The recipes are tested on a few thousand rows.
- No target (the column you will later predict) is needed. Know which columns identify a row. These are the keys.

## Steps
1. Pick the template: `cleaning_pipeline` (survey-style cleaning), `multi_table_join` (several
   tables), `groupby_pivot` (summaries), `excel_multisheet` (one workbook, many sheets).
   Recipe notebooks: `missing_data_and_outliers`, `text_columns_and_regex`,
   `groupby_and_multiindex`, `vectorisation_benchmark`.
2. Run `uv run dskit new 01-data-wrangling/<template> projects/<name>` and fill in `CONFIG`.
3. Check the data's quality first: `dskit.eda.summaries.data_quality` and `missing_table`.
4. Clean with `dskit.wrangle.cleaning`: `clean_column_names`, `dedupe_by_keys`,
   `consolidate_categories`, `coerce_numeric`, `outlier_bounds`.
5. Join with `dskit.wrangle.merging.chain_merge` and read its log of rows and key matches.
6. Summarise with pandas `groupby().agg()`, then `dskit.wrangle.aggregation`: `pivot_with_totals`, `top_n`.
7. Compare row counts and totals before and after every step.

## A good result looks like
- Every change in row count is explained: how many rows went, and why.
- Joins: the log's `matched_share` is 1.00 at each step, or the gap is explained.
- Sums after a summary agree with sums before it. A median pivot leaves empty cells blank, not 0.
- Suspicious: a join that multiplies rows, a total that changes, a column that is suddenly all missing.

## Watch out for
- [Duplicated rows across splits](../../docs/pitfalls.md#duplicated-rows-across-splits): remove duplicates here, before you split data for a model.
- [Target leakage](../../docs/pitfalls.md#target-leakage): do not build columns from the outcome you will later predict.
- [Train/test contamination](../../docs/pitfalls.md#traintest-contamination): filling gaps or capping outliers on all rows is fine for a report. Do not do it on data a model will be tested on.
- Follow `ai/skills/check-data.md` on the result. If the table feeds a model, also run `ai/agents/leakage-auditor.md`.
