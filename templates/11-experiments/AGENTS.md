# 11 Experiments

## Use this when
You will try several models or settings on one problem and want to choose without fooling yourself.
Example: "Which of these ten versions of the model should we ship, and how good is it really?"

## Your data needs
- Enough rows for three parts: training, validation, and a test set you touch once.
- A metric agreed before the first try, in a [decision brief](../decision_brief.md).
- A simple baseline you can run first, such as always the most common answer.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Several tries of different kinds | `11-experiments/experiment_log` |
   | Tune one classifier's settings | `11-experiments/tune_a_model` |
2. Run `uv run dskit new 11-experiments/<template> projects/<name>` and fill in `CONFIG`.
3. Run the simplest baseline first, then change one thing per try and say what changed.
4. Log every try, its validation score, and its training score with `dskit.experiments.ExperimentLog`, including the tries that did worse.
5. Choose on the [validation set](../../docs/glossary.md#splitting-and-validation), or by [cross-validation](../../docs/glossary.md#splitting-and-validation), and prefer the simpler try when scores are close.
6. Score the chosen try on the test set once, and report the validation score as flattered by the choice (`dskit.experiments.best_of_many` shows by how much).

## A good result looks like
- The chosen try beats the baseline by more than the spread between folds or seeds.
- Training and validation scores stay close for the chosen try.
- The test score is a little below the validation score, as choosing predicts.
- Suspicious: a test score above every validation score, or a winner that changes with the seed.

## Watch out for
- [Test set reused for tuning](../../docs/pitfalls.md#test-set-reused-for-tuning)
- [No baseline](../../docs/pitfalls.md#no-baseline)
- [Result within noise](../../docs/pitfalls.md#result-within-noise): a gain of a few rows in a thousand is luck until shown otherwise.
- [Unstable cross-validation scores](../../docs/pitfalls.md#unstable-cross-validation-scores)
- [Overfitting](../../docs/pitfalls.md#overfitting)
- Ask the `evaluation-skeptic` and `leakage-auditor` reviewers (in `ai/agents/`) to check the work.
