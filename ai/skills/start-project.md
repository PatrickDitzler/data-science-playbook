# Start a project

Use this when someone wants to start a new analysis and is not sure where to begin.

Goal: the user leaves with a filled-in decision brief, a copied template, a filled-in `CONFIG`, and the right local guide.
Use everyday words.
Define any technical term you must use (see `docs/glossary.md`).

## 1. Frame the decision
Before reading records, agree on the decision, owner, success, comparison, and actions.
Leave the shared template blank.
If every result leads to the same action, say so: the analysis cannot change the decision.
`dskit new` copies the brief into the project in step 4; save the answers there.

## 2. Understand the question
Ask one or two questions at a time, and wait for answers:
- What do you want to predict, compare, group, or forecast? Ask for one concrete example.
- What does one row of your data describe (a customer, a day, a review)?
- Which files may you read, where may results go, and what compute or download limits apply?
- For prediction, which column holds the answer?
- Does the data have dates, and does order matter?

## 3. Map it to a problem type
Use `docs/index.md`.
| The user says | Problem type | Template |
|---|---|---|
| "what is in my table" | 01 exploration | `01-data-wrangling/explore_table` |
| "combine / summarize" | 01 data wrangling | `01-data-wrangling/multi_table_join` or `01-data-wrangling/groupby_pivot` |
| "is there a difference between groups" | 02 statistics | `02-statistics/compare_groups` (`ab_test` for an A/B test) |
| "predict a number" | 03 regression | `03-regression/tabular_regression` |
| "predict yes or no / a category" | 04 classification | `04-classification/binary_classification` (`multiclass_classification` for three or more classes) |
| "find natural groups" | 05 clustering | `05-clustering/segmentation` |
| "see the data in 2D" | 06 dimensionality reduction | `06-dimensionality-reduction/embed_and_plot` |
| "forecast the next values" | 07 time series | `07-time-series/forecast_baselines` |
| "sort text into categories" | 08 NLP | `08-nlp/text_classification` (`feedback_themes` to find themes) |
| "classify images" | 09 deep learning | `09-deep-learning/image_classifier` |
| "adapt an open model to my labels" | 10 fine-tuning | `10-model-finetuning/finetune_text_classifier` |
| "compare several attempts" | 11 experiments | `11-experiments/experiment_log` |
| "find the unusual rows" | 12 anomaly detection | `12-anomaly-detection/anomaly_detection` |

Explain the choice and ask if two types fit.
If missed cases are costly, consider `04-classification/imbalanced_classification` and agree on the cost of false alarms too.

## 4. Copy the template
```
uv run dskit list
uv run dskit new <category>/<template> projects/<name>
```
Use `projects/<name>`: git ignores that folder, so the user's data and results stay out of commits.

## 5. Fill in CONFIG with the user
Read the selected template folder's `AGENTS.md` and follow `ai/skills/plan-validation.md`.
Open the copied `.py` file.
Go through each `CONFIG` key, explain it in one line, and agree on the value.
Ask before you choose the target or the metric, or drop any column.

## 6. Hand over
- Point to the template folder's `AGENTS.md` and sum up its "Watch out for" list.
- Follow `ai/skills/check-data.md` before modeling. Report unresolved decisions, including any mismatch between the split and the intended use.
- Run `uv run dskit run projects/<name>/<file>.py` from the playbook folder once the plan is agreed, then open the saved `.ipynb`.
