# How the templates work

Every template in `templates/` is a notebook saved as a `.py` file: plain Python where
each `# %%` line starts a cell. The finished `.ipynb` sits next to it. It runs top to
bottom on a demo dataset. To use it on your own data, you edit one cell, `CONFIG`, and
nothing else.

```powershell
uv run dskit list
```

```powershell
uv run dskit new 03-regression/tabular_regression my-project
```

`dskit new` copies the `.py` file and a short README into `projects/my-project/`. Git ignores
`projects/`. Open the `.py` file in VS Code with the Python and Jupyter extensions, pick
the project's `.venv` as the Python to use, and run each cell. Or run it from the terminal.
It saves the finished `.ipynb` next to the file:

```powershell
uv run dskit run projects/my-project/tabular_regression.py
```

## Layout of a template

1. **Title and purpose:** the question it answers, the steps it takes and the worked
   example that uses the same methods on real data.
2. **`CONFIG`:** a dictionary with every setting, each with a comment. The first key is
   always `DATA`.
3. **Imports:** standard libraries, then `dskit`. Templates call `dskit` functions and do
   not define their own helpers, so a fix reaches every template at once.
4. **Load and split:** `dskit.data.load_table` loads the data. If the template fits a model,
   it splits the data into training and test sets before looking at it.
5. **Work sections:** explore, compare against a baseline, tune or choose, in that order.
6. **Final evaluation:** the test set is used once, in the last section, so its score is a fair
   preview of how the model does on new data.

Every template folder also has an `AGENTS.md` with the same five headings: use this when,
your data needs, steps, a good result looks like, and watch out for. Read it to see quickly
whether a template fits your problem.

## Common CONFIG keys

| Key | Meaning |
|---|---|
| `DATA` | a registered dataset name (`uv run python -m dskit.doctor --datasets` lists them) or a path to a CSV, Parquet or Excel file |
| `TARGET` | the column to predict |
| `POSITIVE_LABEL` | for classification, the value you want the model to find |
| `NUMERIC`, `CATEGORICAL`, `ORDINAL` | the feature columns by type. Ordinal columns have ordered labels, listed from low to high |
| `MODELS` | which models to compare. Every comparison table also has a baseline row (`dummy`, `majority` or "always negative") |
| `TEST_SIZE` | the share of rows kept back for the final test |
| `MAX_ROWS` | use only this many rows so a first run is quick. `None` uses all rows |
| `EPOCHS`, `BATCH_SIZE`, `MAX_LENGTH` | training settings for neural and fine-tuning templates |
| `FEATURES`, `N_GROUPS`, `METHODS` | for grouping templates: the columns to group on, how many groups to ask for, and which clustering methods to try |
| `TEXT_COLUMN`, `DATE_COLUMN`, `N_THEMES`, `METHOD` | for text themes: the message column, when each message came in, how many themes, and `nmf` or `kmeans` |
| `GROUP_COLUMN` | for `explain_groups`: the column that holds each row's group, or `None` to let k-means find groups |
| `MODEL`, `ROWS_TO_EXPLAIN`, `SHAP_ROWS`, `LIME_SEEDS` | for `explain_a_model`, which shows why a yes/no model decides, with SHAP and LIME: the model to explain, which test rows to explain one by one, how many test rows SHAP ranks inputs on, and how many seeds check LIME. See [explaining-models.md](explaining-models.md) |
| `EXPLAIN` | in `tabular_regression` and `text_classification`: `True` adds the "Explain the model" section at the end. For a yes/no model, use `explain_a_model` |

## Bring your own data

1. **Get it into one table.** One row per thing you are describing (a customer, a test, a
   day) and one column per measurement. Several files? Start with
   `01-data-wrangling/multi_table_join`. Messy? Start with `01-data-wrangling/cleaning_pipeline`.
2. **Save it as CSV, Parquet or Excel** outside the repo, or in your `projects/<name>/` folder,
   which git ignores. Never commit your data.
3. **Point `CONFIG["DATA"]` at it:** `"DATA": "C:/path/to/my_data.csv"`. A relative path is
   read from the notebook's own folder.
4. **Set the column lists.** Every column you list must exist. Columns you leave out are
   ignored. Leave out identifiers (customer numbers, names) and anything only known after
   the outcome you are predicting.
5. **Run it once with a small `MAX_ROWS`** to check that it works end to end. Then set it
   to `None` for the real run.
6. **Check before you trust it.** Ask your AI assistant to follow
   `ai/skills/check-data.md` on the data first, then `ai/skills/review-analysis.md` on the
   finished notebook (see [ai/README.md](../ai/README.md)). Compare
   every score with the baseline row.

Take care with personal data. Keep it out of the repository. Remove names and contact
details before analysis when you can. Do not paste it into notebooks you share.

## FAST mode

With `DSKIT_FAST=1` the templates run on a small sample or fake stand-in data, and try
fewer settings and training rounds. The tests use this mode. Its numbers only show that
the code runs. They are not results.
