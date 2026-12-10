# Review an analysis

Use this before calling any analysis done.
Four reviewers check it, and you merge their reports, worst first.

Input: a notebook source (`notebook.py`, or the copied template `.py`) and its finished `.ipynb`, or a project folder.
If the user did not say which, ask.

## 1. Run the four reviews
The reviewers are `ai/agents/leakage-auditor.md`, `ai/agents/fit-auditor.md`, `ai/agents/evaluation-skeptic.md`, and `ai/agents/stats-skeptic.md`.
If you can hand work to helpers, give each reviewer to its own helper and run them together.
If not, play each role yourself, one at a time, and finish one report before you start the next.
Each review gets the same short brief:
- the path to the notebook source and the finished notebook;
- the question the analysis answers, and the target if known;
- "Read your role file and return your report in its format. Do not download data or write any file, except scratch files outside the repo. Check on the full data the notebook used, not FAST mode. If it is not in `data/raw/`, list that under Could not check. Check every number in the Findings and README against an output."

Do not say what you expect a reviewer to find.
If you play the roles yourself, judge each one fresh.

## 2. Check their evidence
For every finding, open the file and cell they cite and confirm the evidence is there.
Drop a finding whose evidence does not hold up, and say so in the report.
Merge duplicates (two reviewers reporting the same problem) into one finding.
If the notebook uses SHAP or LIME, check each claim against `docs/explaining-models.md`.
Look for held-out rows, additivity, permutation importance, LIME stability, and no causal wording.

## 3. Merge into one report
```
Overall verdict: PASS | CONCERNS | FAIL   (the worst verdict among the findings you kept)
Reviewer verdicts: leakage-auditor X, fit-auditor X, evaluation-skeptic X, stats-skeptic X

Findings (most serious first):
1. [FAIL|CONCERN] <What>  (reviewer)
   Evidence: <file, cell, number, or code>
   In plain words: <why it matters>
   Fix: <the specific change>

Checked and found fine: <merged list>
Could not check: <merged list, with reasons>
Dropped findings: <any whose evidence did not hold, and why>
```
Order: first anything that breaks the main result (leakage, test set reuse).
Then misleading scores, then fit, then wording.

## 4. Next step
Ask the user whether to fix the findings.
To fix, change the notebook source, rebuild it (`uv run poe build --only <name>`, or `uv run dskit run <file>` for a project), and check the main numbers again.
Report any number that changed.
