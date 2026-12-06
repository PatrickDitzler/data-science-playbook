# 02 Statistics

## Use this when
You want to know whether groups really differ, or what a survey says about a population.
Example: "Do patients on the new diet have lower blood pressure than the others?"

## Your data needs
- One row per person or unit, a group column (categories) and an outcome column (numbers).
  For a category outcome, use `dskit.stats.tests.chi_square_independence`.
- At least about 20 rows per group. Use more if the outcome is lopsided (skewed).
- For surveys: the codebook and, if published, the survey weight column.

## Steps
1. Run `uv run dskit new 02-statistics/compare_groups projects/<name>`. Use `survey_recode` for coded survey data.
2. Fill in `CONFIG`: the group column, the outcome column and alpha. Alpha is the cut-off for
   calling a result significant. Keep 0.05 unless your team agreed another value.
3. Plot the groups first: `dskit.eda.plots.box_by_group`.
4. Run `dskit.stats.tests.compare_groups`. It picks a test for bell-shaped data (Welch's
   t-test, ANOVA) or a rank test for skewed data (Mann-Whitney, Kruskal-Wallis).
5. Report the effect size next to every p-value (`cohens_d`, `cramers_v`). The p-value says how
   surprising the gap would be if there were no real difference. The effect size says how big
   the gap is.
6. More than two groups: `compare_groups` also returns Tukey pairs (`tukey_hsd`), which show
   which groups differ.
7. Surveys: recode with `dskit.wrangle.cleaning.recode_with_codebook`. Report weighted and
   unweighted results side by side. Weighted results speak for the population; unweighted
   ones speak only for the people who answered.

## A good result looks like
- A sentence in real units: "the diet group's systolic pressure is 6 mmHg lower on average".
- The test used, why it was chosen, the p-value, the effect size and the group sizes.
- Plausible: a moderate effect with a small p-value from a decent sample. Suspicious: a huge
  effect from a tiny sample, or a tiny effect called important because the sample is huge.

## Watch out for
- [Violated test assumptions](../../docs/pitfalls.md#violated-test-assumptions)
- [Multiple comparisons](../../docs/pitfalls.md#multiple-comparisons)
- [Effect too small to matter](../../docs/pitfalls.md#effect-too-small-to-matter)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation)
- Run `stats-skeptic` before you report.
