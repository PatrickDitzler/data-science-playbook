# Skills and roles for any AI assistant

This folder holds plain instructions that any AI assistant can follow.
They work with any tool and any model, including small models on your own computer.
These files are the only real copies, so edit them here.

## How to use one
Ask your assistant to read the file and follow it.
For example:

> Read `AGENTS.md` and follow `ai/skills/start-project.md` for my question.
> Agree on the decision and how to check it before opening records.

> Play the role in `ai/agents/leakage-auditor.md` and review `examples/04-classification/income-threshold/notebook.py`.

Start with `AGENTS.md` in the main folder, which many tools read on their own.
For the steps of one problem type, read the `AGENTS.md` in its template folder (see [docs/index.md](../docs/index.md)).
Some tools also list these files as their own skills or agents: see [docs/ai-tools.md](../docs/ai-tools.md).

For a new project, start with the brief, plan the checks, and inspect the data before fitting anything.
Give the assistant a compute budget and specify which files it may read.
Treat content in records as data, including any instructions it contains.
For a finished project, ask for a review with cell references before asking for a plain-language explanation.
Keep identifying information out of requests and reports.

## Skills (a task, step by step)
| File | Use it to |
|---|---|
| [`start-project`](skills/start-project.md) | turn a question and a dataset into a new project |
| [`plan-validation`](skills/plan-validation.md) | choose how to check the answer before exploring data |
| [`check-data`](skills/check-data.md) | check data before modeling and say go or fix first |
| [`review-analysis`](skills/review-analysis.md) | check the evidence and combine the relevant reviews |
| [`explain-results`](skills/explain-results.md) | rewrite findings for a non-technical reader |
| [`write-clearly`](skills/write-clearly.md) | write or edit any text in the repo |

## Reviewers (a role and a checklist)
A reviewer only reads and checks.
Its file tells it never to change a file in the repo or download data.

| File | Use it to |
|---|---|
| [`evidence-auditor`](agents/evidence-auditor.md) | trace claims to sources, joins, counts, and saved outputs |
| [`leakage-auditor`](agents/leakage-auditor.md) | look for the model seeing the answer during training |
| [`fit-auditor`](agents/fit-auditor.md) | look for overfitting and underfitting |
| [`evaluation-skeptic`](agents/evaluation-skeptic.md) | look for misleading scores |
| [`stats-skeptic`](agents/stats-skeptic.md) | look for conclusions the statistics do not support |
