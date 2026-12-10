"""Plan an A/B test on a rate, such as the share of visitors who sign up, and check it.

* :func:`sample_size`: visitors each group needs to catch a given lift.
* :func:`detectable_lift`: the smallest lift a given number of visitors can catch.
* :func:`two_proportion_p`: the p-value for a gap between two rates.
* :func:`peeking_simulation`: how often "stop when p < 0.05" raises a false alarm.

All tests are two-sided. The power math uses Cohen's h, the gap between two rates on a
scale where the same gap means the same at 10% as at 50%.
"""

from __future__ import annotations

import numpy as np
from scipy import stats
from statsmodels.stats.power import NormalIndPower
from statsmodels.stats.proportion import proportion_effectsize

from dskit import settings


def sample_size(baseline: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Return the visitors each group needs so a real ``lift`` is found ``power`` of the time.

    ``baseline`` is the current rate, such as 0.10, and ``lift`` the change in it you care
    about, such as 0.01 for 10% to 11%. Round up, because you cannot recruit part of a visitor.
    """
    cohens_h = abs(proportion_effectsize(baseline + lift, baseline))
    per_group = NormalIndPower().solve_power(
        effect_size=cohens_h, alpha=alpha, power=power, ratio=1.0
    )
    return int(np.ceil(per_group))


def detectable_lift(
    baseline: float, n_per_group: int, alpha: float = 0.05, power: float = 0.8
) -> float:
    """Return the smallest rise above ``baseline`` that ``n_per_group`` visitors catch reliably.

    This is the minimum detectable effect. A smaller real lift may well go unseen.
    """
    cohens_h = NormalIndPower().solve_power(nobs1=n_per_group, alpha=alpha, power=power, ratio=1.0)
    upper = np.sin(np.arcsin(np.sqrt(baseline)) + cohens_h / 2) ** 2
    return float(upper - baseline)


def two_proportion_p(successes_a, n_a, successes_b, n_b):
    """Return two-sided p-values for the gap between two rates (pooled z-test).

    Works on single numbers or on arrays of the same shape.
    """
    successes_a, successes_b = np.asarray(successes_a, float), np.asarray(successes_b, float)
    n_a, n_b = np.asarray(n_a, float), np.asarray(n_b, float)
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
