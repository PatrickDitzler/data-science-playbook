# Skills and roles for any AI assistant

This folder holds plain instructions that any AI assistant can follow.
They work with any tool and any model, including small models on your own computer.
These files are the only real copies, so edit them here.

## How to use one
Ask your assistant to read the file and follow it.
For example:

> Read `ai/skills/check-data.md` and follow it for `data/sample/credit.csv`.

> Play the role in `ai/agents/leakage-auditor.md` and review `examples/04-classification/income-threshold/notebook.py`.

Start with `AGENTS.md` in the main folder, which many tools read on their own.
For the steps of one problem type, read the `AGENTS.md` in its template folder (see [docs/index.md](../docs/index.md)).
Some tools also list these files as their own skills or agents: see [docs/ai-tools.md](../docs/ai-tools.md).

## Skills (a task, step by step)
| File | Use it to |
|---|---|
| [`start-project`](skills/start-project.md) | turn a question and a dataset into a new project |
| [`check-data`](skills/check-data.md) | check data before modeling and say go or fix first |
| [`review-analysis`](skills/review-analysis.md) | run the four reviewers and merge their reports into one |
| [`explain-results`](skills/explain-results.md) | rewrite findings for a non-technical reader |
| [`write-clearly`](skills/write-clearly.md) | write or edit any text in the repo |

## Reviewers (a role and a checklist)
A reviewer only reads and checks.
Its file tells it never to change a file in the repo or download data.

| File | Use it to |
|---|---|
| [`leakage-auditor`](agents/leakage-auditor.md) | look for the model seeing the answer during training |
| [`fit-auditor`](agents/fit-auditor.md) | look for overfitting and underfitting |
| [`evaluation-skeptic`](agents/evaluation-skeptic.md) | look for misleading scores |
| [`stats-skeptic`](agents/stats-skeptic.md) | look for conclusions the statistics do not support |
