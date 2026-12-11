# Can a small chat model tag every piece of feedback with a theme and a subcategory?

This example puts one theme and one subcategory from a fixed list on every piece of feedback, so a team can count what people write about.
It writes the list down as a file, scores a small open chat model, `SmolLM2-360M-Instruct`, against two baselines on 100 items labeled before any model ran, and then counts the tags on a sample of VS Code issues, as the [notebook](notebook.ipynb) shows in detail.
It follows the [feedback themes](../feedback-themes/README.md) example, which finds the themes, and the [LLM eval first](../llm-eval-first/README.md) example, which shows how to score a chat model.

**Only the small local model has been run.**
Hosted models are not yet tested: the code can call one with three settings, but no hosted model has scored this eval set.
A decisions model (JEV, through OpenRouter's Decisions API) is built in and tested against canned replies, but **it has not been run**: no key was available, so it has no scores here.

## What you'll learn
- How to put feedback from any source into one table with five columns: `source`, `source_id`, `url`, `created_at`, and `text`.
- How to write a taxonomy, a fixed list of themes and subcategories with definitions, as a file a program checks.
- How to ask a chat model for an answer a program can read, and count format failures apart from wrong answers.
- How to score theme and subcategory accuracy with intervals, against a majority-class baseline and a cross-validated TF-IDF model.
- How to save every answer under a hash of the text, the taxonomy, and the model name, so a long run can stop and resume.
- How to turn tags into counts by theme, by source, and by month, with example excerpts and links.
- How a decisions model's probabilities can send unsure items to a person, and how to check them by confidence band (built, not yet run).

## Result
**The small chat model cannot do this task: 83 of its 100 answers are format failures, and it gets 7 themes and 4 subcategories right.**
Most of its answers copy the list of themes back instead of choosing from it.
A word-count model (TF-IDF plus logistic regression), cross-validated on the same 100 items, gets 41 subcategories right, against 16 for always guessing the most common one.
On themes it only ties that guess, at 64.
Its counts on a sample of 480 issues put almost everything in the four AI subcategories, so they are not fit to plan with yet.
The next step is a larger model scored on the same 100 items, and more labeled items.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Taxonomy: [`taxonomy.csv`](taxonomy.csv), six themes with two to four subcategories each, plus "other".
- Eval set: [`eval_set.csv`](eval_set.csv), 100 labeled excerpts with their issue numbers and links.
- Notes on the misses: [`miss_notes.csv`](miss_notes.csv), one row per chat-model miss with the group it was sorted into by hand.
- Saved answers: written to `data/outputs/feedback_tagging/answers.csv`, which git ignores, so no answers are committed.
- Data: issues opened on microsoft/vscode from December 2025 to November 2026, as in the feedback themes example.
  `uv run poe fetch --only customer_feedback` downloads them, with each issue's number and link.
  The text belongs to its authors, so only the eval set's excerpts are committed.
- Privacy: contact details are masked before any text goes into a prompt.
  A hosted model, if you set one, receives the masked text of every item it tags.
- Model: `HuggingFaceTB/SmolLM2-360M-Instruct` (Apache-2.0 license, 360M parameters), run on your own computer with no account or key.
  FAST mode uses `SmolLM2-135M-Instruct`, a smaller model from the same family, on 20 eval items.
- Another model: set `DSKIT_LLM_BASE_URL`, `DSKIT_LLM_MODEL`, and, if needed, `DSKIT_LLM_API_KEY`, as the notebook's "Use another model" section explains.
- Decisions model: `typesafe/jev-1.13` through OpenRouter, which needs a key; see "How to test the decisions model" below.
  Without a key, its step prints one line and the rest of the notebook runs as before.
- Results: [`metrics.json`](metrics.json), written only by `poe build` with the local model.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.
  You need the optional `finetune` extra (`uv sync --inexact --extra finetune`).
  A FAST-mode check skips this notebook until both models are in the cache.

### One table for every source
Map each export onto the same five columns, and the notebook works on any of them.
The tool types below are examples only.

| Column | Issue tracker (used here) | Feedback board | Support desk | Call transcripts |
|---|---|---|---|---|
| `source` | "VS Code issues" | the board's name | the desk's name | the tool's name |
| `source_id` | issue number | post id | ticket id | call id |
| `url` | issue link | post link | ticket link | recording link |
| `created_at` | date opened | date posted | date opened | call date |
| `text` | title and body | title and description | first message | what the customer said |

### How the eval set was labeled
- The 100 items in [`eval_set.csv`](eval_set.csv) were drawn at random, with seed 42, from the VS Code issues left after the team's own test items are set aside.
- Each text is an excerpt of at most 250 characters, the same excerpt the chat model reads.
- An AI assistant (Claude), working for the repository's owner, wrote the theme and subcategory of every item before any model in the notebook ran, from the excerpt and the taxonomy definitions only.
- Where an item fits two subcategories, the label follows what the person mainly asks for, and where the excerpt is too short to tell, the label is "other".
- These labels are a first draft for the owner to review, not a gold standard.

### How to test the decisions model
Nothing below has been run yet; the steps are what the code expects.
1. Set the key in the environment, never in a file: `DSKIT_DECISIONS_API_KEY`.
   `DSKIT_DECISIONS_BASE_URL` defaults to `https://openrouter.ai/api/alpha` and `DSKIT_DECISIONS_MODEL` to `typesafe/jev-1.13`, so set them only for another service with the same request and reply shape.
2. Rebuild this notebook, as [run an example](../../../docs/commands.md#run-an-example) shows.
   Step 6 then asks the model about the 100 eval items, and its answers are saved, so a stopped run resumes without paying twice.
3. Expect a cost of well under one US cent.
   Each item takes one or two requests, and a rough guess, not measured, is 1,000 to 1,500 input tokens per item, so 100,000 to 150,000 tokens in all.
   OpenRouter listed JEV at $0.042 per million input tokens, with no charge for output, when checked in December 2026; the price may have changed.
   The notebook prints the cost the service reports.
4. Read these numbers:
   - the "decisions model" row in the Step 7 table: theme and subcategory accuracy with intervals, against TF-IDF's 0.64 and 0.41;
   - its format failures: a refusal, or an option that was not offered, at either question;
   - the paired gap against TF-IDF, with its McNemar p-value;
   - in "Use the probabilities", how many items need a person, and whether accuracy rises from band to band.
     If it does not, the probabilities do not help choose which items to check.

The service receives the masked excerpt of each eval item.
Its answers keep the probabilities of every option and the cost, in `data/outputs/feedback_tagging/answers.csv`.

### What to try next
None of these has been built or run here.
- A hosted model, scored on the same 100 items against the same baselines.
- A second source, mapped onto the five columns.
- Long call transcripts, split into parts of a few hundred words before tagging.
- A cheap classifier trained on the chat model's tags, for large volumes.

## Terms
[LLM and prompt](../../../docs/glossary.md#patterns-time-and-text), [taxonomy](../../../docs/glossary.md#patterns-time-and-text), [eval set](../../../docs/glossary.md#patterns-time-and-text), [format failure](../../../docs/glossary.md#patterns-time-and-text), [decisions model](../../../docs/glossary.md#patterns-time-and-text), [error analysis](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [cross-validation](../../../docs/glossary.md#splitting-and-validation), [TF-IDF](../../../docs/glossary.md#patterns-time-and-text), [accuracy](../../../docs/glossary.md#scores-for-predicting-categories), [Wilson interval](../../../docs/glossary.md#statistics), [McNemar's test](../../../docs/glossary.md#statistics), [FAST mode](../../../docs/glossary.md#data-and-set-up)
