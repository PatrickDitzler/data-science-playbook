# Check the data

Use this before training a model or running statistical tests on new data.
It ends with go or fix first.

Look at the data, but do not change any project file.
Loading a registered name (a dataset listed in `src/dskit/data/datasets.toml`) may download that dataset into the git-ignored `data/raw/` folder.
Load it the way the project does:
```python
from dskit.data import load_table
from dskit.eda.summaries import data_quality, missing_table, describe_numeric

df = load_table("<registered name or path>")
```
If the result is [stand-in data](../../docs/glossary.md#data-and-set-up) (`dskit.data.loaders.is_stand_in(df)`), say so first.
Its numbers mean nothing.

## Checks
Ask the user for the target column if it is not obvious.
Do not guess.
If a model will be trained, set the test rows aside first.
Run checks 2, 6, 7, and 9 on the training rows only.
1. Size: rows and columns (`data_quality(df)`), and rows per class of the target.
2. Missing values: `missing_table(df)`. Flag columns over 30% missing, and the target if any of it is missing.
3. Duplicates: exact duplicate rows, and duplicate IDs (`df[id].duplicated().sum()`).
4. [Identifier columns](../../docs/glossary.md#data-and-set-up): unique to each row (names, IDs, row numbers). They must not be features.
5. Constant or near-constant columns: one value in over 99% of rows.
6. [Class balance](../../docs/glossary.md#data-and-set-up): the share of each target class. Call it imbalanced when a class is in a quarter of rows or fewer.
7. Possible [leakage](../../docs/glossary.md#splitting-and-validation): columns recorded after the outcome, columns built from the target, and any feature that predicts the target almost perfectly on its own.
8. Dates: is there a date column, is the data in time order, and would a random split mix future and past?
9. Odd values: `describe_numeric(df)`. Look for impossible values (age 999, negative prices) and placeholder codes like -1.

## Output
A short table, then a verdict:

| Check | Result | Status |
|---|---|---|
| Size | 1,470 rows, 35 columns | OK |
| Missing values | `income` 42% missing | Fix first |

**Verdict: GO** or **FIX FIRST**.
List the fixes, most important first.
Name the pitfall from `docs/pitfalls.md` that each one prevents.

Explain every flagged item in plain words.
For example: "`EmployeeNumber` is only a label.
A model could memorize it instead of learning anything useful."
