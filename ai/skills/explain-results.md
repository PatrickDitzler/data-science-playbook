# Explain the results

Use this when results go to a manager, a client, or anyone who is not a data scientist.

Input: a finished notebook, its README, or a results table.
Read the numbers from the finished notebook.
Never round them into something they are not.
If you have no review-analysis report for it, say so at the top.
If a key check failed or the run used practice data, explain the gap before making any recommendation.
Trace every figure to a cell, group, time period, and denominator.
Say whether the result clears the owner's agreed bar and whether the uncertainty could change that decision.

## Rules
- No unexplained technical words. If you need one, define it in the same sentence, using the wording in `docs/glossary.md`.
- Every number gets a practical meaning: "recall 0.82" becomes "it catches about 8 in 10 real cases".
- Compare with the baseline in plain words: "a simple rule that always guesses 'no' would be right 76% of the time".
- Associations stay associations: "linked with", not "causes".
- Short sentences, one idea per sentence, under one page.

## Structure
```
## The question
One or two sentences, in the reader's words.

## What the analysis found
Three bullets at most, each with its key number and what it means.

## How sure to be
Sample size, how much the result moved across checks, and what the reviewers flagged.
Describe how uncertain the answer is using the evidence available.

## What this does not show
Limits: who or what the data does not cover, causation, time period, and stand-in or sample data.

## What to do next
One to three concrete actions, each tied to a finding.
```

## Before handing over
Re-read as someone who has never heard of a p-value or a confusion matrix.
Every figure you quote must match the notebook, and a plain version says "about".
