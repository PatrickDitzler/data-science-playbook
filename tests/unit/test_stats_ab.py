"""Checks for dskit.stats.ab against known answers and its own simulation."""

from __future__ import annotations

import numpy as np
import pytest

from dskit.stats import ab


def test_sample_size_and_detectable_lift_agree():
    per_group = ab.sample_size(0.10, 0.01)
    assert 14_000 < per_group < 15_500  # about 14,700 per group for 10% to 11%
    assert ab.detectable_lift(0.10, per_group) == pytest.approx(0.01, abs=5e-5)
    assert ab.sample_size(0.10, 0.02) < per_group  # a bigger lift needs fewer visitors


def test_two_proportion_p_matches_a_chi_square_test():
    from scipy.stats import chi2_contingency

    table = [[120, 880], [150, 850]]
    expected = chi2_contingency(table, correction=False).pvalue
    assert ab.two_proportion_p(120, 1000, 150, 1000) == pytest.approx(expected)
    assert ab.two_proportion_p(0, 10, 0, 10) == pytest.approx(1.0)


def test_peeking_raises_false_alarms_and_one_look_does_not():
    result = ab.peeking_simulation(rate=0.1, n_per_group=4_000, looks=10, runs=1_000)
    assert 0.02 < result["false_alarms_one_look"] < 0.08
    assert result["false_alarms_peeking"] > 2 * result["false_alarms_one_look"]
    assert np.all(np.diff(result["by_look"]) >= 0)
    assert result["by_look"][-1] == result["false_alarms_peeking"]
