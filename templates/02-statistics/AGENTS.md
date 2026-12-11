# 02 Statistics

## Use this when
You want to know whether groups really differ, or what a survey says about a population.
Example: "Do patients on the new diet have lower blood pressure than the others?"

## Your data needs
- One row per person or unit, a group column (categories), and an outcome column (numbers). For a category outcome, use `dskit.stats.tests.chi_square_independence`.
- At least about 20 rows per group, and more if the outcome is lopsided ([skewed](../../docs/glossary.md#statistics)).
- For surveys: the [codebook](../../docs/glossary.md#data-and-set-up) and, if published, the survey weight column.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Compare an outcome across groups | `compare_groups` |
   | Coded survey data | `survey_recode` |
   | Plan an A/B test on a rate, or read its result | `ab_test` (`dskit.stats.ab`) |
2. Run `uv run dskit new 02-statistics/<template> projects/<name>` and fill in `CONFIG`: the group column, the outcome column, and alpha. [Alpha](../../docs/glossary.md#statistics) is the cut-off for calling a result significant: keep 0.05 unless your team agreed on another value.
3. Plot the groups first: `dskit.eda.plots.box_by_group`.
4. Run `dskit.stats.tests.compare_groups`. It picks a test for bell-shaped data ([Welch's t-test, ANOVA](../../docs/glossary.md#statistics), or Welch's ANOVA when three or more groups differ in spread) or a rank test for skewed data (Mann-Whitney, Kruskal-Wallis).
5. Report the [effect size](../../docs/glossary.md#statistics) (how big the gap is: `cohens_d`, `cramers_v`) next to every [p-value](../../docs/glossary.md#statistics) (how surprising the gap would be if there were no real difference).
6. More than two groups: `compare_groups` also returns Tukey pairs (`tukey_hsd`), which show which groups differ. They assume equal spread, so read `posthoc_note` when the result has one.
7. Surveys: recode with `dskit.wrangle.cleaning.recode_with_codebook`. Report [weighted](../../docs/glossary.md#statistics) and unweighted results side by side: weighted results speak for the population, unweighted ones only for the people who answered.
8. A/B test: set the sample size before the test starts (`dskit.stats.ab.sample_size`), and read the result once, at the planned size.

## A good result looks like
- A sentence in real units: "the diet group's systolic pressure is 6 mmHg lower on average".
- The test used, why it was chosen, the p-value, the effect size, and the group sizes.
- Plausible: a moderate effect with a small p-value from a decent sample.
- Suspicious: a huge effect from a tiny sample, or a tiny effect called important because the sample is huge.

## Watch out for
- [Violated test assumptions](../../docs/pitfalls.md#violated-test-assumptions)
- [Multiple comparisons](../../docs/pitfalls.md#multiple-comparisons)
- [Effect too small to matter](../../docs/pitfalls.md#effect-too-small-to-matter)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation)
- A/B test: checking the p-value as data arrives and stopping at the first small one makes false alarms far more common.
- Run `stats-skeptic` before you report.
