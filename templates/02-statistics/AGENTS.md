# 02 Statistics

## Use this when
You want to know whether groups really differ, or what a survey says about a population.
Example: "Do patients on the new diet have lower blood pressure than the others?"

## Your data needs
- One row per person or unit, a group column (categories), and an outcome column (numbers). For a category outcome, use `dskit.stats.tests.chi_square_independence`.
- Check that rows are independent. For repeated measurements on the same person, pair the rows by ID and use `paired_t` or `wilcoxon_signed_rank` when their assumptions fit.
- Plan the sample size for the smallest gap worth acting on. Small or lopsided ([skewed](../../docs/glossary.md#statistics)) groups need extra care.
- For surveys: the [codebook](../../docs/glossary.md#data-and-set-up) and, if published, the survey weight column.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Compare an outcome across groups | `compare_groups` |
   | Coded survey data | `survey_recode` |
   | Plan an A/B test on a rate, or read its result | `ab_test` (`dskit.stats.ab`) |
2. Run `uv run dskit new 02-statistics/<template> projects/<name>` and fill in `CONFIG`: the group column, the outcome column, and alpha. [Alpha](../../docs/glossary.md#statistics) is the cut-off for calling a result significant: keep 0.05 unless your team agreed on another value.
3. For group comparisons, agree on the question first. A difference in averages and a tendency toward higher ranks are different questions. Plot the groups with `dskit.eda.plots.box_by_group`.
4. Use `dskit.stats.tests.compare_groups` to explore the assumptions. It suggests a test for means ([Welch's t-test, ANOVA](../../docs/glossary.md#statistics), or Welch's ANOVA) or ranks (Mann-Whitney, Kruskal-Wallis). Never choose the smallest p-value.
5. Report the [effect size](../../docs/glossary.md#statistics) (how big the gap is: `cohens_d`, `cramers_v`) next to every [p-value](../../docs/glossary.md#statistics) (how surprising the gap would be if there were no real difference).
6. For three or more groups, report the adjusted pairwise p-values in `posthoc`. Plain ANOVA uses Tukey pairs. The other tests use the [Holm correction](../../docs/glossary.md#statistics) to limit false alarms across pairs.
7. For surveys, recode with `dskit.wrangle.cleaning.recode_with_codebook`. Show [weighted](../../docs/glossary.md#statistics) and unweighted estimates on the same rows. Check who is missing and how the sample was drawn before making population claims.
8. For a 50/50 A/B test, plan the sample size with `dskit.stats.ab.sample_size`. Keep one row per assigned visitor, check lost outcomes by group, and read the result once at the planned end.

## A good result looks like
- A sentence in real units: "the diet group's systolic pressure is 6 mmHg lower on average".
- The test used, why it was chosen, the p-value, the effect size, and the group sizes.
- State whether the range of plausible differences includes effects large enough to matter. An inconclusive result is worth reporting.

## Watch out for
- [Violated test assumptions](../../docs/pitfalls.md#violated-test-assumptions)
- [Multiple comparisons](../../docs/pitfalls.md#multiple-comparisons)
- [Effect too small to matter](../../docs/pitfalls.md#effect-too-small-to-matter)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation)
- A/B test: checking the p-value as data arrives and stopping at the first small one makes false alarms far more common.
- Run `stats-skeptic` before you report.
