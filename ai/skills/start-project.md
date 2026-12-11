# Start a project

Use this when someone wants to start a new analysis and is not sure where to begin.

Goal: the user leaves with a filled-in decision brief, a copied template, a filled-in `CONFIG`, and the right local guide.
Use everyday words.
Define any technical term you must use (see `docs/glossary.md`).

## 1. Frame the decision
Before any data, fill in `templates/decision_brief.md` with the user, one part at a time: the decision, who owns it, what success looks like, the metric with its bar and baseline, and the action after each result.
If every result leads to the same action, say so: the analysis cannot change the decision.
`dskit new` copies the brief into the project in step 4; save the answers there.

## 2. Understand the question
Ask one or two questions at a time, and wait for answers:
- What do you want to predict, compare, group, or forecast? Ask for one concrete example.
- What does one row of your data describe (a customer, a day, a review)?
- Where is the file, and roughly how many rows and columns?
- Is there a column holding the answer you want to predict? Which one?
- Does the data have dates, and does order matter?

## 3. Map it to a problem type
Use `docs/index.md`.
Typical mapping:
| The user says | Problem type | Template |
|---|---|---|
| "clean / combine / summarize" | 01 data wrangling | `01-data-wrangling/cleaning_pipeline` |
| "is there a difference between groups" | 02 statistics | `02-statistics/compare_groups` (`ab_test` for an A/B test) |
| "predict a number" | 03 regression | `03-regression/tabular_regression` |
| "predict yes or no / a category" | 04 classification | `04-classification/binary_classification` (`multiclass_classification` for three or more classes) |
| "find natural groups" | 05 clustering | `05-clustering/segmentation` |
| "see the data in 2D" | 06 dimensionality reduction | `06-dimensionality-reduction/embed_and_plot` |
| "forecast the next values" | 07 time series | `07-time-series/forecast_baselines` |
| "sort text into categories" | 08 NLP | `08-nlp/text_classification` (`feedback_themes` to find themes) |
| "adapt an open model to my labels" | 10 fine-tuning | `10-model-finetuning/finetune_text_classifier` |
| "find the unusual rows" | 12 anomaly detection | `12-anomaly-detection/anomaly_detection` |

Give the choice and the reason in one sentence.
If two types fit, say so and ask.
If the yes class is a quarter of rows or fewer, use `04-classification/imbalanced_classification`.

## 4. Copy the template
```
uv run dskit list
uv run dskit new <category>/<template> projects/<name>
```
Use `projects/<name>`: git ignores that folder, so the user's data and results stay out of commits.

## 5. Fill in CONFIG with the user
Open the copied `.py` file.
Go through each `CONFIG` key, explain it in one line, and agree on the value.
Ask before you choose the target or the metric, or drop any column.

## 6. Hand over
- Point to the template folder's `AGENTS.md` and sum up its "Watch out for" list.
- Suggest running the `check-data` skill before any modeling.
- Tell the user how to run it: open the notebook, or run `uv run dskit run projects/<name>/<file>.py` from the playbook folder (it saves the `.ipynb`).
