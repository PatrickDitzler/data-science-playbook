"""Plan an A/B test on a rate, such as the share of visitors who sign up, and check it.

* :func:`sample_size`: visitors each group needs to catch a given lift.
* :func:`detectable_lift`: the smallest lift a given number of visitors can catch.
* :func:`check_assignments`: validate one row per visitor for a planned 50/50 split.
* :func:`two_proportion_p`: the p-value for a gap between two rates.
* :func:`peeking_simulation`: how often "stop when p < 0.05" raises a false alarm.

All tests are two-sided. The power math uses Cohen's h, which accounts for how the
spread of a rate changes with its starting value.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from dskit import settings


def _check_share(value: float, name: str) -> None:
    """Stop with a plain message unless ``value`` is strictly between 0 and 1."""
    if not 0 < value < 1:
        raise ValueError(
            f"{name} is {value}, but it must be between 0 and 1 (not 0 or 1 itself), "
            "because it is a share. Write 10% as 0.10."
        )


def sample_size(baseline: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Return the visitors each group needs so a real ``lift`` is found ``power`` of the time.

    ``baseline`` is the current rate, such as 0.10, and ``lift`` the change in it you care
    about, such as 0.01 for 10% to 11%. Round up, because you cannot recruit part of a visitor.
    """
    _check_share(baseline, "baseline")
    _check_share(baseline + lift, "baseline + lift")
    _check_share(alpha, "alpha")
    _check_share(power, "power")
    if lift == 0 or power <= alpha:
        raise ValueError(
            "A sample size needs a nonzero lift and power above alpha. Check the plan."
        )
    cohens_h = abs(proportion_effectsize(baseline + lift, baseline))
    per_group = NormalIndPower().solve_power(
        effect_size=cohens_h, alpha=alpha, power=power, ratio=1.0
    )
    return int(np.ceil(per_group))


def detectable_lift(
    baseline: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8, ratio: float = 1.0
) -> float:
    """Return the smallest rise above ``baseline`` that ``n_per_group`` visitors catch reliably.

    This is the minimum detectable effect. A smaller real lift may well go unseen.
    For groups of different sizes, pass the first group's size as ``n_per_group`` and set
    ``ratio`` to the second group's size divided by the first's.
    """
    _check_share(baseline, "baseline")
    _check_share(alpha, "alpha")
    _check_share(power, "power")
    if power <= alpha:
        raise ValueError("Power must exceed alpha. Check the plan before calculating a lift.")
    if n_per_group < 1 or not np.isfinite(ratio) or n_per_group * ratio < 1:
        raise ValueError(
            f"n_per_group is {n_per_group} and ratio is {ratio}, but both groups need at least "
            "one visitor. Pass a group size of 1 or more and a ratio above 0."
        )
    cohens_h = NormalIndPower().solve_power(
        nobs1=n_per_group, alpha=alpha, power=power, ratio=ratio
    )
    angle = np.arcsin(np.sqrt(baseline)) + cohens_h / 2
    if angle >= np.pi / 2:
        raise ValueError(
            f"With {n_per_group} visitors and a baseline of {baseline}, no rise that stays "
            "below 100% is large enough to catch reliably. Use more visitors."
        )
    return float(np.sin(angle) ** 2 - baseline)


def check_assignments(
    df: pd.DataFrame, group: str, outcome: str, control, treatment, visitor_id: str | None = None
) -> tuple[pd.DataFrame, float]:
    """Check a 50/50 randomized test with one row per assigned visitor before comparing rates.

    Return arm totals in control, treatment order and the p-value for the split.
    A missing outcome leaves the original assignment in the split check, then stops
    the comparison. Dropping such rows can favor one arm even when both lose equal counts.
    """
    labels = [control, treatment]
    if pd.isna(control) or pd.isna(treatment) or control == treatment:
        raise ValueError("Set CONTROL and TREATMENT to two distinct, nonmissing group labels.")
    if group == outcome:
        raise ValueError("Group and outcome use the same column. Choose two different columns.")
    if visitor_id is not None and (df[visitor_id].isna().any() or not df[visitor_id].is_unique):
        raise ValueError(
            "Visitor IDs are missing or repeated. Check for one row per assigned visitor."
        )
    unexpected = ~df[group].isin(labels)
    if unexpected.any():
        raise ValueError(
            f"{unexpected.sum():,} rows have a missing or unexpected assignment. "
            "Check the group labels and assignment log before comparing rates."
        )
    by_arm = df.groupby(group, observed=True)[outcome]
    assigned = by_arm.size().reindex(labels, fill_value=0)
    if (assigned == 0).any():
        raise ValueError(
            "One or both groups have no visitors. Check the assignment log and labels."
        )
    split_p = float(stats.binomtest(int(assigned.iloc[0]), len(df), 0.5).pvalue)
    missing = assigned - by_arm.count()
    if missing.any():
        counts = ", ".join(
            f"{label}: {missing[label]:,} of {assigned[label]:,}" for label in labels
        )
        raise ValueError(
            f"Missing outcomes by assigned group ({counts}). Check tracking and follow-up "
            "before comparing rates. A missing outcome is not a zero."
        )
    if split_p < 0.001:
        raise ValueError(
            f"Split check failed for a 50/50 plan ({assigned.iloc[0]:,} and {assigned.iloc[1]:,} "
            "assigned, p < 0.001). Check assignment and lost records before comparing rates."
        )
    if not df[outcome].isin([0, 1]).all():
        raise ValueError(f"{outcome} must hold only 0 and 1. Check the outcome coding.")
    groups = pd.DataFrame({"visitors": assigned, "conversions": by_arm.sum()}).reindex(labels)
    groups["rate"] = groups["conversions"] / groups["visitors"]
    return groups, split_p


def two_proportion_p(successes_a, n_a, successes_b, n_b):
    """Return two-sided p-values for the gap between two rates (pooled z-test).

    Works on single numbers or on arrays of the same shape.
    """
    successes_a, successes_b = np.asarray(successes_a, float), np.asarray(successes_b, float)
    n_a, n_b = np.asarray(n_a, float), np.asarray(n_b, float)
    for successes, total in ((successes_a, n_a), (successes_b, n_b)):
        if not np.all(
            np.isfinite(total)
            & (total > 0)
            & (total == np.floor(total))
            & (successes >= 0)
            & (successes <= total)
            & (successes == np.floor(successes))
        ):
            raise ValueError(
                "Use whole counts, at least one visitor per group, and successes between "
                "zero and the number of visitors."
            )
    pooled = (successes_a + successes_b) / (n_a + n_b)
    std_error = np.sqrt(pooled * (1 - pooled) * (1 / n_a + 1 / n_b))
    with np.errstate(divide="ignore", invalid="ignore"):
        z = np.where(std_error > 0, (successes_b / n_b - successes_a / n_a) / std_error, 0.0)
    return 2 * stats.norm.sf(np.abs(z))


def peeking_simulation(
    rate: float = 0.10,
    n_per_group: int = 10_000,
    looks: int = 20,
    runs: int = 2_000,
    alpha: float = 0.05,
    seed: int = settings.SEED,
) -> dict:
    """Simulate A/A tests, where both groups have the same ``rate``, so every alarm is false.

    Each run adds visitors in ``looks`` equal batches and tests after every batch. Returns
    the share of runs that ever show p < ``alpha`` (stopping at the first one), the share
    that show it only at the final look, and the running share after each look.
    """
    rng = np.random.default_rng(seed)
    batch = n_per_group // looks
    seen = batch * np.arange(1, looks + 1)
    successes_a = rng.binomial(batch, rate, size=(runs, looks)).cumsum(axis=1)
    successes_b = rng.binomial(batch, rate, size=(runs, looks)).cumsum(axis=1)
    alarm = two_proportion_p(successes_a, seen, successes_b, seen) < alpha
    ever = np.logical_or.accumulate(alarm, axis=1)
    return {
        "runs": runs,
        "looks": looks,
        "visitors_per_look": batch,
        "false_alarms_peeking": float(ever[:, -1].mean()),
        "false_alarms_one_look": float(alarm[:, -1].mean()),
        "by_look": ever.mean(axis=0),
    }
