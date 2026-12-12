# Review an analysis

Use this before reporting a finding from a project, worked example, or notebook.
Collect the brief, source, saved output, and intended report.
If the scope is unclear, identify the missing file or question.

## 1. Check what ran
For a project, run `uv run dskit status projects/<name>/<file>.py` if available.
Check the actual input version, settings, overrides, row limits, warnings, and output cells separately.
A matching file does not prove that the input or the conclusion is right.
Never turn [FAST mode](../../docs/commands.md#fast-mode), practice, or substitute numbers into findings.

## 2. Get independent reviews
Use the five roles in [the reviewer directory](../README.md#reviewers-a-role-and-a-checklist).
Always apply the evidence review.
Use the others where applicable and give a reason for each role that does not apply.
If helpers are available, give each applicable reviewer to a different helper and run them together.
Otherwise finish one report before starting the next.
Give each the same brief without suggesting a verdict.

> Read your role file in `ai/agents/` and return its report.
> Review the supplied question, source, output, and report against the decision brief.
> Check the full data used if authorized and available locally.
> Never download data or write files in the repo.
> Respect the user's privacy and compute limits.
> Trace each finding and README number to an output, and report anything you could not verify.

## 3. Challenge the evidence
Open every cited cell and verify each objection.
Try a counterexample to the main claim, such as a different denominator or a group split.
For SHAP or LIME, check [the explanation guide](../../docs/explaining-models.md).
Merge duplicates and record rejected objections with reasons.
Check which failures affect the decision.
An unsupported headline, wrong score, or contaminated test is a failure.
Missing evidence for a key check is at least a concern.
A passing review covers only the checks completed.

## 4. Return one report
```
Overall verdict: PASS | CONCERNS | FAIL
Reviewer verdicts: evidence-auditor, leakage-auditor, fit-auditor, evaluation-skeptic, stats-skeptic
Findings (most serious first):
1. [FAIL|CONCERN] <what, reviewer>
   Evidence: <source, cell, number, or code>
   In plain words: <effect on the decision>
   Fix: <specific change>
Checked and found fine: <verified claims>
Could not check: <what and why>
Dropped findings: <objections rejected and why>
```

Use the worst supported verdict.
If fixes are authorized, correct the source, rerun affected steps, and recheck the numbers.
Report changed results and unverified steps.
If a test result informed the fix, a fresh estimate needs untouched evidence.
