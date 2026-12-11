# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # A/B test template
#
# Did the new version of a page, email, or button change how often people act? In an
# A/B test, visitors are split at random between the current version (A, the control)
# and a new one (B). Because the split is random, a real gap in the rates can be put
# down to the change. This [template](../../docs/glossary.md#data-and-set-up) is a
# notebook you copy and point at your own data. It covers a rate: the share of visitors
# who sign up, click, or buy.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top). Run it twice:
# * **before the test:** set the current rate and the smallest lift worth finding, and
#   read how many visitors each group needs;
# * **after the test:** set your file of visitors, and read the result.
#
# With no file, the demo makes up a test in code, with a true lift it states, so you can
# check the notebook finds it.
#
# The steps:
# 1. Plan the [sample size](../../docs/glossary.md#statistics): the visitors each group
#    needs so a real lift of the size you care about is found most of the time
#    ([power](../../docs/glossary.md#statistics)).
# 2. Check the split: the groups should be about the size the random split promised.
# 3. Read the result as a gap between the rates with a
#    [confidence interval](../../docs/glossary.md#statistics), a range of plausible
#    true gaps, and a [p-value](../../docs/glossary.md#statistics).
# 4. Decide: compare the interval with zero and with the smallest lift worth having.
#
# Decide the sample size before the test starts, and read the result once, at the
# end. Checking the p-value as visitors arrive and stopping at the first p < 0.05
# raises false alarms well above 5%.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): the A/B section of `examples/02-statistics/hypothesis-testing-cookbook/`,
# which also shows the peeking problem.

# %%
CONFIG = {
    # Your data: a path to a CSV, Parquet, or Excel file with one row per visitor, or
    # None to make up a demo test.
    "DATA": None,
    # The column that says which version each visitor saw, and its two values.
    "GROUP": "group",
    "CONTROL": "A",
    "TREATMENT": "B",
    # The 0/1 column: 1 if the visitor did the thing you count (signed up, clicked).
    "OUTCOME": "converted",
    # Planning: the current rate, and the smallest rise worth finding. 0.10 and 0.01
    # mean "10% now; we care about 11% or more".
    "BASELINE_RATE": 0.10,
    "SMALLEST_LIFT": 0.01,
    # The false alarm rate you accept (ALPHA), and the chance of finding a real lift of
    # SMALLEST_LIFT (POWER). 0.05 and 0.8 are the usual choices.
    "ALPHA": 0.05,
    "POWER": 0.8,
    # Demo only: the true rates of A and B in the made-up test.
    "DEMO_RATES": (0.10, 0.112),
}

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from statsmodels.stats.proportion import confint_proportions_2indep

from dskit import settings
from dskit.data import load_table
from dskit.stats.ab import detectable_lift, sample_size, two_proportion_p

pd.set_option("display.precision", 4)
plan = {"alpha": CONFIG["ALPHA"], "power": CONFIG["POWER"]}

# %% [markdown]
# ## 1. Plan the sample size
#
# Smaller lifts need far more visitors: halve the lift and you need about four times
# as many. The table shows the need for a few lifts around yours, so you can trade the
# smallest lift you can find against how long the test runs.

# %%
baseline_rate = CONFIG["BASELINE_RATE"]
lift = CONFIG["SMALLEST_LIFT"]
needed = sample_size(baseline_rate, lift, **plan)
print(f"to find a rise from {baseline_rate:.1%} to {baseline_rate + lift:.1%}: "
      f"{needed:,} visitors per group, {2 * needed:,} in all")  # fmt: skip

nearby_lifts = [lift * scale for scale in (0.5, 1, 1.5, 2)]
pd.DataFrame(
    {
        "lift": nearby_lifts,
        "visitors per group": [sample_size(baseline_rate, other, **plan) for other in nearby_lifts],
    }
).set_index("lift")

# %% [markdown]
# ## 2. Load the test and check the split
#
# A 50/50 random split rarely gives exactly equal groups, but a big gap means visitors
# were lost or sorted wrongly. That is called a sample ratio mismatch, and it makes the
# result untrustworthy. The check below is a binomial test: a p-value under 0.001 is a
# warning sign, and the notebook then marks the result as not to be trusted.
#
# Rows with no outcome are left out, and the outcome must be 0 or 1 in every other row.

# %%
if CONFIG["DATA"] is None:
    rng = np.random.default_rng(settings.SEED)
    rate_a, rate_b = CONFIG["DEMO_RATES"]
    print(f"demo: made-up test, true rates {rate_a:.1%} (A) and {rate_b:.1%} (B), "
          f"so the true lift is {rate_b - rate_a:.1%}")  # fmt: skip
    assigned = rng.permutation(np.repeat([CONFIG["CONTROL"], CONFIG["TREATMENT"]], needed))
    true_rate = np.where(assigned == CONFIG["CONTROL"], rate_a, rate_b)
    converted = rng.random(2 * needed) < true_rate
    df = pd.DataFrame({CONFIG["GROUP"]: assigned, CONFIG["OUTCOME"]: converted.astype(int)})
else:
    df = load_table(CONFIG["DATA"])

missing_outcome = df[CONFIG["OUTCOME"]].isna()
if missing_outcome.any():
    print(f"rows left out because {CONFIG['OUTCOME']} is missing: {missing_outcome.sum():,}")
    df = df[~missing_outcome]
if not df[CONFIG["OUTCOME"]].isin([0, 1]).all():
    odd_values = df.loc[~df[CONFIG["OUTCOME"]].isin([0, 1]), CONFIG["OUTCOME"]].unique()[:5]
    raise ValueError(
        f"{CONFIG['OUTCOME']} holds values other than 0 and 1, such as {list(odd_values)}. "
        "The rates are worked out by adding up this column, so they would be wrong. "
        "Recode it to 1 for visitors who did the thing you count and 0 for the rest."
    )
labels_wanted = [CONFIG["CONTROL"], CONFIG["TREATMENT"]]
labels_missing = [label for label in labels_wanted if label not in set(df[CONFIG["GROUP"]])]
if labels_missing:
    raise ValueError(
        f"{CONFIG['GROUP']} has no rows with the value(s) {labels_missing}. "
        f"It holds {sorted(df[CONFIG['GROUP']].dropna().unique(), key=str)[:10]}. "
        "Set CONTROL and TREATMENT in CONFIG to two of those values."
    )

groups = df.groupby(CONFIG["GROUP"])[CONFIG["OUTCOME"]].agg(visitors="size", conversions="sum")
groups = groups.loc[labels_wanted]
groups["rate"] = groups["conversions"] / groups["visitors"]

n_a, n_b = groups["visitors"]
split_p_value = binomtest(int(n_a), int(n_a + n_b), 0.5).pvalue
print(f"split: {n_a:,} and {n_b:,} visitors; p-value for an even split {split_p_value:.3f}")
split_failed = split_p_value < 0.001
if split_failed:
    print("warning: the groups are too uneven for a 50/50 random split (sample ratio "
          "mismatch). Find out where visitors were lost before you trust any number below.")  # fmt: skip
if n_a < needed or n_b < needed:
    print(f"warning: fewer visitors than the {needed:,} per group the plan needs")
groups

# %% [markdown]
# ## 3. Read the result
#
# The lift is B's rate minus A's. The 95% confidence interval is the range of true lifts
# that fit the data. The detectable lift is the smallest real lift these visitor counts
# find with the planned power; a smaller one may well go unseen.
#
# The interval decides the result in step 4, and the p-value comes from a slightly
# different formula, so very close to the cut-off the two can disagree.

# %%
conversions_a, conversions_b = groups["conversions"]
rate_a_seen, rate_b_seen = groups["rate"]
seen_lift = rate_b_seen - rate_a_seen
low, high = confint_proportions_2indep(
    conversions_b, n_b, conversions_a, n_a, compare="diff", method="newcomb",
    alpha=CONFIG["ALPHA"],
)  # fmt: skip
p_value = float(two_proportion_p(conversions_a, n_a, conversions_b, n_b))
level = 1 - CONFIG["ALPHA"]
print(f"lift {seen_lift:+.2%}, {level:.0%} interval {low:+.2%} to {high:+.2%}; "
      f"p-value {p_value:.4f}")  # fmt: skip
detectable = detectable_lift(baseline_rate, n_a, ratio=n_b / n_a, **plan)
print(f"detectable lift with these visitors: {detectable:.2%}")

fig, ax = plt.subplots(figsize=(7, 1.8))
ax.errorbar(seen_lift, 0, xerr=[[seen_lift - low], [high - seen_lift]], fmt="o", capsize=6)
ax.axvline(0, color="gray", linestyle="--", label="no change")
ax.axvline(lift, color="green", linestyle=":", label="smallest lift worth finding")
ax.set_yticks([])
ax.set_xlabel("lift (B minus A)")
ax.legend(loc="upper left", fontsize=8)
plt.show()

# %% [markdown]
# ## 4. Decide
#
# * **The whole interval is above zero:** B raised the rate. If it is also above the
#   smallest lift worth having, the gain is big enough to matter.
# * **The whole interval is below zero:** B lowered the rate.
# * **The interval covers zero:** the test cannot tell. It does not show that B has no
#   effect; a lift up to the top of the interval still fits the data.

# %%
if low > 0:
    verdict = "B raised the rate"
    verdict += " by at least the smallest lift worth finding" if low >= lift else ""
elif high < 0:
    verdict = "B lowered the rate"
else:
    verdict = f"no clear answer: the true lift could be anywhere from {low:+.2%} to {high:+.2%}"
if split_failed:
    verdict = f"split check failed, do not trust this result: {verdict}"
print(verdict)
