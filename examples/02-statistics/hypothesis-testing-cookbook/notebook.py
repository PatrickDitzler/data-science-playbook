# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # A hypothesis-testing cookbook: penguins and restaurant tips
#
# **Many data questions come down to whether a difference is real or could be luck.**
# Get it wrong and you act on noise, or miss something that matters.
#
# To answer it, you pick a statistical test that fits your data. This notebook covers
# the everyday cases on two small public datasets:
#
# * Is an average different from a target value?
# * Do two groups differ?
# * Do paired measurements differ?
# * Do counts match what you expected?
# * Are two categories related?
# * Do several groups differ?
#
# Every test reports a p-value. That is the chance of seeing a difference at least this
# big if there were really none. Small (below 0.05 here) means a difference this big
# would be rare if there were really none. It is not the chance that the difference is
# real.
#
# On a big sample, a tiny p-value can come from a difference too small to matter. So
# every test also reports an effect size, which says how big the difference is. You
# also check each test's assumptions before trusting its result.
#
# The effect sizes you meet here:
# * Cohen's d (d_z for paired data): the gap between averages, in standard deviations.
# * Rank-biserial r: from -1 to 1, how often values in one group beat the other's.
# * Cohen's w and Cramer's V: how far counts sit from "no link", from 0 upward.
# * Eta squared and epsilon squared: the share of variation that lines up with the group.
#
# Labels such as "small" or "large" are rough conventions, not rules.
#
# **Data:** Palmer penguins (CC0) and the restaurant tips data from Bryant and Smith
# (1995), both loaded through seaborn.

# %%
from itertools import combinations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests

from dskit import settings
from dskit.data import load_dataset
from dskit.eda.plots import box_by_group
from dskit.stats import ab
from dskit.stats.tests import (
    chi_square_gof,
    chi_square_independence,
    compare_groups,
    decision_table,
    equal_variance,
    kruskal_wallis,
    mann_whitney,
    normality_by_group,
    one_sample_t,
    one_way_anova,
    paired_t,
    results_table,
    tukey_hsd,
    two_sample_t,
    wilcoxon_signed_rank,
)

pd.set_option("display.precision", 4)
pd.set_option("display.max_colwidth", 120)
ALPHA = 0.05

# %% [markdown]
# ## Choosing a test
#
# Start from your question and the type of data. Most questions have two tests:
#
# * The **parametric** test assumes the data in each group is roughly normal (a
#   bell-shaped curve), or that the groups are large.
# * The **rank-based** test replaces values with their rank order, so it needs no bell
#   curve. The cost: it finds real differences a little less often when the data
#   really is normal.

# %%
decision_table()

# %% [markdown]
# ## The data

# %%
penguins = load_dataset("penguins").dropna().reset_index(drop=True)
tips = load_dataset("tips")
tips["tip_pct"] = tips["tip"] / tips["total_bill"] * 100
print(f"penguins: {len(penguins)} complete rows; tips: {len(tips)} restaurant bills")
tips[["total_bill", "tip", "tip_pct", "size"]].describe()

# %%
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
axes[0].hist(tips["tip_pct"], bins=30)
axes[0].axvline(15, color="black", linestyle="--")
axes[0].set(xlabel="tip as % of bill", ylabel="bills", title="Tip percentage")
box_by_group(penguins, "species", "flipper_length_mm", ax=axes[1])
axes[1].set_title("Flipper length by species")
box_by_group(tips, "day", "tip_pct", ax=axes[2], order=["Thur", "Fri", "Sat", "Sun"])
axes[2].set_title("Tip percentage by day")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Is a mean different from a benchmark? One-sample t-test
#
# A common rule of thumb is a 15% tip. Do these diners tip 15% on average? The
# one-sample t-test compares one average with a fixed value.

# %%
tip_vs_15 = one_sample_t(tips["tip_pct"], 15, alpha=ALPHA, name="mean tip percentage")
print(tip_vs_15)

# %% [markdown]
# The t-test assumes the average would follow a bell curve if you repeated the sample.
# With a few hundred bills, that holds even though tip percentages are lopsided. A Q-Q
# plot compares the data with a bell curve. If they match, the dots form a straight
# line. Here the line bends at the top because of a few unusually generous tips.
#
# The table runs the Shapiro-Wilk test, which asks whether the data could come from a
# bell curve. As a rank-based check, run the Wilcoxon signed-rank test against 15.
# That test assumes the tips spread evenly on both sides of 15, and the long tail of
# generous tips breaks that. So also run the sign test, which assumes nothing about
# the shape: it only counts how many tips are above 15 and how many are below.

# %%
normality_by_group(tips, None, "tip_pct")

# %%
fig, ax = plt.subplots(figsize=(5.5, 4.5))
stats.probplot(tips["tip_pct"], dist="norm", plot=ax)
ax.set_title("Q-Q plot: tip percentage")
plt.show()

tip_vs_15_rank = wilcoxon_signed_rank(tips["tip_pct"], np.full(len(tips), 15.0),
                                      alpha=ALPHA, labels=("tip percentage", "15%"))  # fmt: skip
print(tip_vs_15_rank)

tips_above_15 = int((tips["tip_pct"] > 15).sum())
tips_below_15 = int((tips["tip_pct"] < 15).sum())
sign_test = stats.binomtest(tips_above_15, tips_above_15 + tips_below_15, 0.5)
print(f"sign test: {tips_above_15} tips above 15% and {tips_below_15} below, "
      f"p = {sign_test.pvalue:.3f}")  # fmt: skip

# %% [markdown]
# ## Do two independent groups differ? Welch's t-test and Mann-Whitney
#
# Do smokers and non-smokers tip a different share of the bill? Use Welch's t-test by
# default. Unlike the classic Student's t-test, it does not assume both groups have the
# same variance (spread). So it stays correct when they do not.
#
# Levene's test checks whether the spreads differ. Mann-Whitney is the rank-based
# version of the two-group comparison.

# %%
smokers = tips.loc[tips["smoker"] == "Yes", "tip_pct"]
non_smokers = tips.loc[tips["smoker"] == "No", "tip_pct"]

print(equal_variance(tips, "smoker", "tip_pct", alpha=ALPHA))
normality_by_group(tips, "smoker", "tip_pct")

# %%
smoker_t = two_sample_t(smokers, non_smokers, alpha=ALPHA, labels=("smokers", "non-smokers"))
smoker_rank = mann_whitney(smokers, non_smokers, alpha=ALPHA, labels=("smokers", "non-smokers"))
print(smoker_t)
print(smoker_rank)

# %% [markdown]
# A test can miss a real difference. The minimum
# detectable effect is the smallest gap this sample finds 80% of the time. That 80% is
# called the power of the test.
#
# Welch's t-test lets each group keep its own spread, so the figure below does too. It
# starts from the standard error of the gap, which is how far the gap between the two
# averages moves from one sample to the next by chance. A gap of about 2.8 standard
# errors is found 80% of the time at the 0.05 cut-off.

# %%
gap_std_error = np.sqrt(smokers.var() / len(smokers) + non_smokers.var() / len(non_smokers))
min_effect_points = (stats.norm.ppf(1 - ALPHA / 2) + stats.norm.ppf(0.8)) * gap_std_error
print(f"standard error of the gap: {gap_std_error:.2f} percentage points")
print(f"minimum detectable effect: about {min_effect_points:.1f} percentage points")

# %% [markdown]
# Here is a clearer case: the body mass of male and female Adelie penguins.

# %%
adelie = penguins[penguins["species"] == "Adelie"]
adelie_sex_t = two_sample_t(
    adelie.loc[adelie["sex"] == "Male", "body_mass_g"],
    adelie.loc[adelie["sex"] == "Female", "body_mass_g"],
    alpha=ALPHA, labels=("male Adelie", "female Adelie"),
)  # fmt: skip
print(adelie_sex_t)

# %% [markdown]
# ## Do paired measurements differ? Paired t-test and Wilcoxon signed-rank
#
# For each bill, compare the actual tip with what a 15% tip would have been. Both
# numbers come from the same party, so they are paired. The test looks at each party's
# difference. That removes the large swings from one bill to the next. A paired t-test
# is the same as a one-sample t-test of those differences against zero.

# %%
standard_tip = tips["total_bill"] * 0.15
tip_paired = paired_t(tips["tip"], standard_tip, alpha=ALPHA,
                      labels=("the actual tip", "a 15% tip"))  # fmt: skip
tip_paired_rank = wilcoxon_signed_rank(tips["tip"], standard_tip, alpha=ALPHA,
                                       labels=("the actual tip", "a 15% tip"))  # fmt: skip
print(tip_paired)
print(tip_paired_rank)
print("same as a one-sample t on the differences:",
      np.isclose(stats.ttest_1samp(tips["tip"] - standard_tip, 0).statistic,
                 tip_paired.statistic))  # fmt: skip

# %% [markdown]
# The two tip tests ask different questions. The one-sample test averages each party's
# tip *percentage*. So a small bill with a generous tip counts as much as a large bill.
# The paired test averages the *dollar* gap between the actual tip and 15% of the bill.
# So large bills count for more. Say exactly what you want to know, and that tells you
# which test is right.
#
# To see which bills carry the percentage result, split the bills at the median bill.
# Then test each half against 15%.

# %%
median_bill = tips["total_bill"].median()
bill_halves = {
    f"bill <= {median_bill:.2f}": tips.loc[tips["total_bill"] <= median_bill, "tip_pct"],
    f"bill > {median_bill:.2f}": tips.loc[tips["total_bill"] > median_bill, "tip_pct"],
}
pd.DataFrame(
    [{"bills": name, "n": len(half), "mean_tip_pct": half.mean(),
      "p_value_vs_15": stats.ttest_1samp(half, 15).pvalue} for name, half in bill_halves.items()]
).set_index("bills")  # fmt: skip

# %% [markdown]
# To see how fragile the percentage result is, drop the most generous tips a few at a
# time and rerun the t-test. A bootstrap confidence interval shows the plausible range for
# the mean. It draws a new sample of bills from the data many times, allowing the same
# bill to be picked twice. The spread of those means shows how much the mean could
# move.

# %%
tip_sorted = tips["tip_pct"].sort_values(ascending=False)
pd.DataFrame(
    [{"top tips dropped": dropped, "mean_tip_pct": tip_sorted.iloc[dropped:].mean(),
      "p_value_vs_15": stats.ttest_1samp(tip_sorted.iloc[dropped:], 15).pvalue}
     for dropped in [0, 1, 3, 5]]
).set_index("top tips dropped")  # fmt: skip

# %%
rng = np.random.default_rng(settings.SEED)
boot_means = [rng.choice(tips["tip_pct"].to_numpy(), len(tips)).mean() for _ in range(5000)]
boot_low, boot_high = np.percentile(boot_means, [2.5, 97.5])
print(f"95% bootstrap CI for the mean tip percentage: {boot_low:.1f}% to {boot_high:.1f}%")

# %% [markdown]
# ## Do counts match expected shares? Chi-square goodness of fit
#
# Were the recorded bills spread evenly over the four days the restaurant was watched?
# The goodness-of-fit test compares counts with the counts you expected.

# %%
day_counts = tips["day"].value_counts().reindex(["Thur", "Fri", "Sat", "Sun"])
days_even = chi_square_gof(day_counts, alpha=ALPHA)
print(days_even)
days_even.details["table"]

# %% [markdown]
# ## Are two categorical variables related? Chi-square test of independence
#
# This test checks whether knowing one category tells you about the other. It needs
# expected counts of about 5 or more in most cells of the table. So each result also
# shows the share of cells below 5.

# %%
species_island = chi_square_independence(penguins, "species", "island", alpha=ALPHA)
print(species_island)
print("share of expected counts below 5:",
      round(species_island.details["share_expected_below_5"], 2))  # fmt: skip
species_island.details["table"]

# %%
smoker_time = chi_square_independence(tips, "smoker", "time", alpha=ALPHA)
print(smoker_time)
smoker_time.details["table"]

# %% [markdown]
# ## Do three or more groups differ? One-way ANOVA with Tukey HSD
#
# Does flipper length differ between the three penguin species? ANOVA (analysis of
# variance) answers "is at least one average different?". Tukey HSD (honestly
# significant difference) then compares every pair. It keeps the overall chance of a
# false alarm at 5%, even across many comparisons.
#
# The ANOVA effect size is eta squared: the share of all the variation in flipper
# length that lines up with species. 0 means none, 1 means all of it.

# %%
print(equal_variance(penguins, "species", "flipper_length_mm", alpha=ALPHA))
normality_by_group(penguins, "species", "flipper_length_mm")

# %% [markdown]
# Gentoo fails the Shapiro-Wilk check, but you keep ANOVA here. Its skew is mild, the
# groups are large, and the spreads match. ANOVA tolerates that well. The
# Kruskal-Wallis test below is the rank-based check on that choice.

# %%
flipper_anova = one_way_anova(penguins, "species", "flipper_length_mm", alpha=ALPHA)
print(flipper_anova)
print(kruskal_wallis(penguins, "species", "flipper_length_mm", alpha=ALPHA))
tukey_hsd(penguins, "species", "flipper_length_mm", alpha=ALPHA)

# %% [markdown]
# ## When the assumptions fail: Kruskal-Wallis
#
# Tip percentages are lopsided, with a few extreme values. So use the rank-based
# Kruskal-Wallis test to compare days. ANOVA is shown beside it for comparison.

# %%
normality_by_group(tips, "day", "tip_pct")

# %%
day_kruskal = kruskal_wallis(tips, "day", "tip_pct", alpha=ALPHA)
day_anova = one_way_anova(tips, "day", "tip_pct", alpha=ALPHA)
print(day_kruskal)
print(day_anova)

# %% [markdown]
# ## One call: check assumptions and pick the test
#
# `compare_groups` checks for a bell curve and for equal spread. It then picks the
# parametric or the rank-based test. A group of 30 or more rows with mild skew counts
# as bell-shaped enough, the same judgment as for flipper length above. For
# bell-shaped groups whose spreads differ, it picks Welch's ANOVA, which does not
# assume equal spread. It returns both tests, so you can check its choice. The checks
# it ran are in the result too.

# %%
bill_by_species = compare_groups(penguins, "species", "bill_length_mm", alpha=ALPHA)
print(bill_by_species["equal_variance"])
bill_by_species["normality"]

# %%
print("chosen:     ", bill_by_species["chosen"])
print("alternative:", bill_by_species["alternative"])

# %% [markdown]
# The `posthoc` table uses Tukey HSD after plain ANOVA, as here.
# After Welch's ANOVA it compares pairs with Welch's t-test. After Kruskal-Wallis
# it uses Mann-Whitney. Both alternatives apply Holm's correction to limit false
# alarms across pairs. Here is how the rank comparison works step by step.
# The median gap describes each pair. The test compares ranks.

# %%
bill_groups = {
    species: rows["bill_length_mm"].to_numpy()
    for species, rows in penguins.groupby("species", observed=True)
}
pair_rows = []
for first, second in combinations(bill_groups, 2):
    test = stats.mannwhitneyu(bill_groups[first], bill_groups[second])
    pair_rows.append({"group_a": first, "group_b": second,
                      "median_diff": np.median(bill_groups[first]) - np.median(bill_groups[second]),
                      "p_value": test.pvalue})  # fmt: skip
rank_posthoc = pd.DataFrame(pair_rows)
rank_posthoc["p_holm"] = multipletests(rank_posthoc["p_value"], alpha=ALPHA, method="holm")[1]
rank_posthoc["reject"] = rank_posthoc["p_holm"] < ALPHA
rank_posthoc

# %%
print("Tukey HSD (parametric follow-up, for comparison):")
bill_by_species["posthoc"]

# %% [markdown]
# ## Planning an A/B test: power, sample size, and peeking
#
# An A/B test splits visitors at random into two groups. Group A sees the current
# version and group B sees a change. Then you compare a rate, such as the share who sign
# up. Because chance alone decides who sees what, a real gap between the groups comes
# from the change.
#
# Three numbers are fixed before the test starts:
#
# * **Minimum detectable effect:** the smallest lift worth acting on, such as a sign-up
#   rate going from 10% to 11%. A smaller real lift may go unseen.
# * **Power:** how often the test finds a real lift of that size, usually 80%.
# * **Sample size:** the visitors each group needs, which follows from the two above
#   and the significance level (alpha, 0.05 here).
#
# Halving the lift you want to catch roughly quadruples the visitors you need.

# %%
BASELINE = 0.10  # the current sign-up rate
plan = pd.DataFrame(
    {"lift (points)": [0.5, 1.0, 2.0]},
).assign(
    **{"new rate": lambda table: (BASELINE * 100 + table["lift (points)"]).map("{:.1f}%".format)},
    **{
        "visitors per group": lambda table: [
            ab.sample_size(BASELINE, lift / 100) for lift in table["lift (points)"]
        ]
    },
)
print(f"baseline rate {BASELINE:.0%}, alpha {ALPHA}, power 80%, two-sided")
plan

# %% [markdown]
# Often the number of visitors is fixed by the traffic you have. Then turn the question
# round: what is the smallest lift this many visitors can catch?

# %%
pd.DataFrame(
    {"visitors per group": [2_000, 5_000, 20_000]},
).assign(
    **{"smallest lift caught (points)": lambda table: [
        round(100 * ab.detectable_lift(BASELINE, visitors), 2)
        for visitors in table["visitors per group"]
    ]},
)  # fmt: skip

# %% [markdown]
# ### Peeking: checking the p-value as the data comes in
#
# It is tempting to watch the p-value every day and stop as soon as it drops below
# 0.05. That raises the false-alarm rate far above 5%. Each look is another chance for
# noise to cross the line, and you stop on the first crossing.
#
# The simulation below runs A/A tests: both groups get the same version, with the same
# 10% rate, so every "significant" result is a false alarm. Each test collects 10,000
# visitors per group, and checks the p-value after every 500 per group.

# %%
peek = ab.peeking_simulation(rate=BASELINE, n_per_group=10_000, looks=20,
                             runs=settings.pick(200, 2_000))  # fmt: skip
print(f"{peek['runs']:,} A/A tests, {peek['looks']} looks each, "
      f"{peek['visitors_per_look']} visitors per group per look")  # fmt: skip
print(f"false alarms, one look at the end: {peek['false_alarms_one_look']:.1%}")
print(f"false alarms, stop at the first p < 0.05: {peek['false_alarms_peeking']:.1%}")

fig, ax = plt.subplots(figsize=(8, 3.5))
ax.plot(np.arange(1, peek["looks"] + 1), 100 * peek["by_look"], marker="o")
ax.axhline(100 * ALPHA, color="black", linestyle="--", label="5%, the rate you signed up for")
ax.set(xlabel="looks so far", ylabel="tests with a false alarm (%)",
       title="Peeking at an A/A test")  # fmt: skip
ax.legend()
plt.show()

# %% [markdown]
# Two plain fixes: fix the sample size before the test and look once at the end, or use
# a method built for repeated looks, such as a sequential test. Kohavi, Tang, and Xu
# cover both, and much more, in the book linked under "Read more".

# %% [markdown]
# ## All results side by side

# %%
summary = results_table(
    [tip_vs_15, tip_vs_15_rank, smoker_t, smoker_rank, adelie_sex_t, tip_paired,
     tip_paired_rank, days_even, species_island, smoker_time, flipper_anova, day_kruskal,
     day_anova],
)  # fmt: skip
summary.index = [
    "tip % vs 15 (t)", "tip % vs 15 (signed-rank)", "smokers vs non-smokers (Welch t)",
    "smokers vs non-smokers (Mann-Whitney)", "Adelie male vs female mass (Welch t)",
    "actual vs 15% tip (paired t)", "actual vs 15% tip (signed-rank)", "bills per day (GOF)",
    "species x island", "smoker x time", "flipper length by species (ANOVA)",
    "tip % by day (Kruskal-Wallis)", "tip % by day (ANOVA)",
]  # fmt: skip
summary[["statistic", "p_value", "effect_name", "effect_size"]]

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# These comparisons illustrate different questions. Outside the adjusted pairwise
# tests, the p-values apply to each comparison separately. Treat them as exploratory.
#
# * **On these 244 bills, the average tip percentage exceeds 15% by 1.1 points.**
#   The average is 16.1% (one-sample t p = 0.006, Cohen's d 0.18), with a 95% bootstrap
#   interval of 15.4% to 16.9%. In dollars against 15% of each bill, the average gap
#   is $0.03 (paired t p = 0.665). Whether that matters depends on the decision.
# * **The two rank-based checks disagree on the 15% question.** The signed-rank test
#   gives p = 0.016, but it assumes tips spread evenly on both sides of 15%, and the
#   long tail of generous tips breaks that. The sign test, which only counts the 135
#   tips above 15% and the 108 below, gives p = 0.095. So the evidence that a typical
#   party tips above 15% is weak.
# * **The percentage result sits in the small bills and is fragile.** Bills at or below
#   the median ($17.80) average 17.7% (p < 0.001), and larger bills average 14.5%
#   (p = 0.254). Dropping the 5 most generous tips moves p from 0.006 to 0.0497, only
#   slightly under the 0.05 cut-off. This is one waiter's tables, so it says little
#   about tips elsewhere.
# * **There is no evidence that smokers and non-smokers tip a different share.** They
#   tip 16.3% and 15.9% of the bill (Welch p = 0.682, d = 0.06). This sample detects
#   gaps of about 2.6 percentage points or more 80% of the time. A smaller gap could go
#   unseen.
# * **Smokers' tip percentages vary far more than non-smokers'.** Levene's test gives
#   p < 0.001, and the variance ratio is 4.5. So one group's variance is 4.5 times the
#   other's, which is why Welch's t-test is the right choice here.
# * **There is no evidence that the tip share differs by day.** Kruskal-Wallis gives
#   p = 0.607 and epsilon squared 0.008. Epsilon squared is the rank-based share of
#   variation tied to the day, so day accounts for almost none of it. Only 19 meals
#   fall on a Friday.
# * **Species goes with most of the variation in penguin flipper length.** One-way ANOVA
#   gives eta squared = 0.775, so species lines up with about three quarters of the
#   variation. Tukey HSD separates all three pairs, with gaps from 5.7 mm (Adelie
#   against Chinstrap) to 27.1 mm (Adelie against Gentoo). Gentoo fails the bell-curve
#   check (Shapiro p = 0.0018), but its skew is mild and Kruskal-Wallis agrees
#   (p < 0.001).
# * **Species and island are strongly linked.** Cramer's V is 0.65, on a 0 to 1 scale
#   where 0 means no link and 1 means island fully tells you species. In this sample,
#   Gentoo penguins were seen only on Biscoe and Chinstraps only on Dream.
# * **Male Adelie penguins are much heavier than females.** They average 4,043 g against
#   3,369 g (d = 2.17). That gap is more than two standard deviations, a very large
#   effect.
# * **The recorded bills are not spread evenly across days.** The goodness-of-fit test
#   gives p < 0.001 and Cohen's w 0.42, a medium gap from an even split, with only 19
#   Friday bills. That tells you more about when the data was collected than about the
#   restaurant.
# * **`compare_groups` makes the same call you make by hand.** For bill length by
#   species, Gentoo fails the bell-curve check (Shapiro p = 0.0199), but its skew is mild
#   and the group is large, so it picks ANOVA (eta squared 0.707). Kruskal-Wallis agrees
#   (epsilon squared 0.714). The rank-based pairwise follow-up with Holm separates all
#   three pairs, as Tukey does.
# * **Catching a small lift in an A/B test takes many visitors.** At a 10% sign-up rate,
#   catching a rise to 11% 80% of the time needs 14,745 visitors per group. Catching a
#   rise to 10.5% needs 57,756, about four times as many, and a rise to 12% needs 3,835.
#   With 5,000 visitors per group, only lifts of about 1.74 points or more are caught
#   that reliably.
# * **Peeking makes false alarms common.** In 2,000 simulated A/A tests with no real
#   difference, one look at the end raises a false alarm 5.0% of the time, as planned.
#   Stopping at the first p < 0.05 over 20 looks raises one 23.9% of the time.
#
# ## Read more
#
# * Ron Kohavi, Diane Tang, and Ya Xu,
#   [Trustworthy Online Controlled Experiments](https://www.cambridge.org/core/books/trustworthy-online-controlled-experiments/D97B26382EB0EB2DC2019A7A7B518F59)
#   (Cambridge University Press, 2020), with notes at
#   [experimentguide.com](https://experimentguide.com/): how to run A/B tests you can
#   trust, from sample size to the traps that fool large companies.
# * Evan Miller, [How not to run an A/B test](https://www.evanmiller.org/how-not-to-run-an-ab-test.html):
#   a short explanation of why peeking misleads.
#
# ## Reuse
#
# * Templates: `templates/02-statistics/compare_groups.py`, and
#   `templates/02-statistics/ab_test.py` for planning and reading an A/B test.
# * Functions: `dskit.stats.tests.compare_groups`, `one_sample_t`, `two_sample_t`,
#   `paired_t`, `mann_whitney`, `wilcoxon_signed_rank`, `chi_square_gof`,
#   `chi_square_independence`, `one_way_anova`, `tukey_hsd`, `kruskal_wallis`,
#   `normality_by_group`, `equal_variance`, `decision_table`, `results_table`;
#   `dskit.stats.ab.sample_size`, `detectable_lift`, `two_proportion_p`,
#   `peeking_simulation`.
