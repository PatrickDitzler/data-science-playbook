# AGENTS.md

## What this repo is
Worked data-science examples sorted by problem type, plus templates to copy and edit.
`dskit` (in `src/dskit`) holds the helpers both use, and a Streamlit app shows a few of them live.
Missing data is downloaded into the git-ignored `data/raw/`; offline, a notebook uses a small sample or stand-in data.

## Setup and checks
- Run `setup.ps1` (Windows) or `setup.sh` (macOS, Linux) once. It installs Python and the libraries with uv.
- `uv run poe test` runs the fast offline tests.
- `uv run poe check` runs style checks, tests, and every notebook in FAST mode (a small sample, or stand-in data).
- `uv run poe doctor` checks the setup and gives the fix for anything missing.
- `uv run poe app` starts the Streamlit app.

## Map
- `src/dskit` reusable helpers: data loading, cleaning, pipelines, metrics, stats, plots.
- `templates` one folder per problem type. Each has an `AGENTS.md` with the steps for that type.
- `examples` finished analyses on real data, one folder each, same problem-type numbering.
- `app` Streamlit pages built on `dskit` and the samples in `data/sample`.
- `tests` unit, notebook, app, scrub, and agent-guidance tests.
- `ai` skills and reviewer roles for any AI assistant: see [ai/README.md](ai/README.md).
- `docs` index of problem types, data sources, [pitfalls](docs/pitfalls.md), [glossary](docs/glossary.md).

## Starting new work
1. Fill in the decision brief (`templates/decision_brief.md`) with the decision's owner, before any data.
2. Find the problem type in `docs/index.md` (or follow `ai/skills/start-project.md`).
3. `uv run dskit list`, then `uv run dskit new <category>/<template> projects/<name>`. Keep every project in `projects/`: git ignores it and the style checks skip it.
4. Edit only the `CONFIG` cell, and read the template folder's `AGENTS.md` before changing anything else.
5. Run it from the playbook folder: `uv run dskit run projects/<name>/<file>.py`.

## Non-negotiables
Detail and fixes for each: [docs/pitfalls.md](docs/pitfalls.md).
- When you train a model, split into train and test before exploring the data.
- Put all preprocessing (filling gaps, scaling) inside a pipeline, so it learns from training rows only.
- When you train a model, fit a baseline (the simplest possible guess) first and show it in every results table.
- Use the fixed seed (`dskit.settings.SEED`), so a rerun gives the same numbers.
- Use the test set once, at the end. Looking at it earlier makes its score too hopeful.
- Report the numbers you got, including disappointing ones.
- Numbers from FAST mode or stand-in data are not results. Say so.
- Never hide warnings. Fix their cause.
- Never commit data, model weights, or personal information. Run outputs go to `data/outputs/`.

## Talking to the user
Assume the user may not know the technical words.
- Define a term the first time you use it (wording in [docs/glossary.md](docs/glossary.md)).
- Say what a number means in practical terms ("misses about 1 in 5 real cases").
- Say how much to trust it (sample size, spread across folds, gap over the baseline).
- Say what it does not show (no causation, no data outside the sample's range).
- Ask before you choose a target or a metric, or drop any data.

## Writing
Follow `ai/skills/write-clearly.md`.
In short:
- One name per thing ("stand-in data", "FAST mode", "worked example", "template"), and a glossary entry for each new term.
- US spelling in prose, Oxford commas, and one sentence per line in markdown files.
- No stray lines: say each fact once, where it belongs, and link to it.
- A finding gives the finding, its number, what it means, and one caveat, in four sentences at most.

## Skills and roles
Each one is a plain file.
To use one, read it and follow it.
Skills are in `ai/skills/<name>.md`.
Reviewers are in `ai/agents/<name>.md`.
For the steps of one problem type, read the `AGENTS.md` in its template folder.

| Name | Kind | Use it to |
|---|---|---|
| `start-project` | skill | turn a question and a dataset into a scaffolded project |
| `check-data` | skill | check data before modeling and say go or fix first |
| `review-analysis` | skill | run the four reviewers and merge their reports into one |
| `explain-results` | skill | rewrite findings for a non-technical reader |
| `write-clearly` | skill | write or edit any text in the repo |
| `leakage-auditor` | reviewer | look for the model seeing the answer during training |
| `fit-auditor` | reviewer | look for overfitting and underfitting |
| `evaluation-skeptic` | reviewer | look for misleading scores |
| `stats-skeptic` | reviewer | look for conclusions the statistics do not support |

## Before saying "done"
- Code change: `uv run poe check` passes.
- Analysis: if `data/raw/` lacks the data, run `uv run poe fetch`. Rerun the notebook on it: `uv run poe build --only <name>` for an example or template, `uv run dskit run <file>` for a project. Then follow `ai/skills/review-analysis.md`, and fix or explain each finding.
