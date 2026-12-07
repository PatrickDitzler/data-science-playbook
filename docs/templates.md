# How the templates work

Every template in `templates/` is a notebook saved as a `.py` file: plain Python where each `# %%` line starts a cell.
The finished `.ipynb` sits next to it.
It runs top to bottom on a demo dataset.
To use it on your own data, you edit one cell, `CONFIG`, and nothing else.

```powershell
uv run dskit list
```

```powershell
uv run dskit new 03-regression/tabular_regression my-project
```

`dskit new` copies the `.py` file, a short README, and a [decision brief](../templates/decision_brief.md) into `projects/my-project/`.
Fill in the brief first, with the person who owns the decision.
Git ignores `projects/`.
Open the `.py` file in VS Code with the Python and Jupyter extensions, pick the project's `.venv` as the Python to use, and run each cell.
Or run it from the terminal.
It saves the finished `.ipynb` next to the file:

```powershell
uv run dskit run projects/my-project/tabular_regression.py
```

## Where your own work lives

Each project you create with `dskit new` lives in `projects/<name>/` inside the playbook folder.
Git ignores `projects/`, so nothing in it is committed or pushed, and `git pull` never touches it.
That keeps your data and results off GitHub, but it also means git does not back them up.

- Keep the brief, the notebook, and your notes in `projects/<name>/`.
- Keep large or private data where your organization says, and point `DATA` in `CONFIG` at it.
  `DSKIT_DATA_DIR` moves the playbook's own data folder, and `DSKIT_OUTPUT_DIR` moves where results and trained models go.
- To keep a project for good or share it with your team, copy its folder into a repository of its own, or into your organization's shared storage.
- Before you share anything, check it against the [responsible data](responsible-data.md) page.

## Layout of a template

1. **Title and purpose:** the question it answers, the steps it takes, and the worked example that uses the same methods on real data.
2. **`CONFIG`:** a dictionary with every setting, each with a comment.
   The first key is always `DATA`.
3. **Imports:** standard libraries, then `dskit`.
   Templates call `dskit` functions and do not define their own helpers, so a fix reaches every template at once.
4. **Load and split:** `dskit.data.load_table` loads the data.
   If the template fits a model, it splits the data into training and test sets before looking at it.
5. **Work sections:** explore, compare against a baseline, and tune or choose, in that order.
6. **Final evaluation:** the test set is used once, in the last section, so its score is a fair preview of how the model does on new data.

Every template folder also has an `AGENTS.md` with the same five headings: use this when, your data needs, steps, a good result looks like, and watch out for.
Read it to see quickly whether a template fits your problem.

## Common CONFIG keys

| Key | Meaning |
|---|---|
| `DATA` | a dataset name, or a path to your file |
| `TARGET` | the column to predict |
| `POSITIVE_LABEL` | for classification, the value you want the model to find |
| `NUMERIC`, `CATEGORICAL`, `ORDINAL` | the feature columns, by type |
| `MODELS` | which models to compare |
| `TEST_SIZE` | the share of rows kept back for the final test |
| `MAX_ROWS` | a row limit for a first run (`None` uses all) |
| `EPOCHS`, `BATCH_SIZE`, `MAX_LENGTH` | training settings for neural and fine-tuning templates |
| `FEATURES`, `N_GROUPS`, `METHODS` | grouping: columns, number of groups, methods |
| `TEXT_COLUMN`, `DATE_COLUMN`, `N_THEMES`, `METHOD` | text themes: messages, dates, number of themes, method |
| `GROUP_COLUMN` | `explain_groups`: each row's group, or `None` |
| `MODEL`, `ROWS_TO_EXPLAIN`, `SHAP_ROWS`, `LIME_SEEDS` | `explain_a_model` settings |
| `EXPLAIN` | `True` adds an "Explain the model" section |

More on some keys:

- `DATA`: a registered dataset name (`uv run python -m dskit.doctor --datasets` lists them) or a path to a CSV, [Parquet](glossary.md#data-and-set-up), or Excel file.
- `ORDINAL`: columns whose labels have an order, listed from low to high.
- `MODELS`: every comparison table also has a [baseline](glossary.md#splitting-and-validation) row (`dummy`, `majority`, or "always negative").
- `N_GROUPS` is how many groups to ask for, and `METHODS` which clustering methods to try.
- `METHOD` for text themes is `nmf` or `kmeans`.
- `GROUP_COLUMN` set to `None` lets k-means find the groups.
- `explain_a_model` shows why a yes/no model decides, with SHAP and LIME.
  `MODEL` is the model to explain, `ROWS_TO_EXPLAIN` the test rows to explain one by one, `SHAP_ROWS` how many test rows SHAP ranks inputs on, and `LIME_SEEDS` how many seeds check LIME.
  See [explaining-models.md](explaining-models.md).
- `EXPLAIN` works in `tabular_regression` and `text_classification`.
  For a yes/no model, use `explain_a_model`.

## Bring your own data

1. **Get it into one table.**
   One row per thing you are describing (a customer, a test, a day) and one column per measurement.
   For several files, start with `01-data-wrangling/multi_table_join`.
   For messy data, start with `01-data-wrangling/cleaning_pipeline`.
2. **Save it as CSV, Parquet, or Excel** outside the repo, or in your `projects/<name>/` folder, which git ignores.
   Never commit your data.
3. **Point `CONFIG["DATA"]` at it:** `"DATA": "C:/path/to/my_data.csv"`.
   A relative path is read from the notebook's own folder.
4. **Set the column lists.**
   Every column you list must exist.
   Columns you leave out are ignored.
   Leave out identifiers (customer numbers, names) and anything only known after the outcome you are predicting.
5. **Run it once with a small `MAX_ROWS`** to check that it works end to end.
   Then set it to `None` for the real run.
6. **Check before you trust it.**
   Ask your AI assistant to follow `ai/skills/check-data.md` on the data first, then `ai/skills/review-analysis.md` on the finished notebook (see [ai/README.md](../ai/README.md)).
   Compare every score with the baseline row.

Take care with personal data.
Keep it out of the repository.
Remove names and contact details before analysis when you can.
Do not paste it into notebooks you share.
