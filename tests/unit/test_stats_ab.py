"""Checks for dskit.stats.ab against known answers and its own simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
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


@pytest.mark.parametrize(
    "successes,total",
    [(12, 10), (-1, 10), (0, 0), (1.5, 10), (1, 4.5), (np.nan, 10), (1, np.inf)],
)
def test_proportions_reject_invalid_counts_in_any_group(successes, total):
    with pytest.raises(ValueError, match="whole counts"):
        ab.two_proportion_p(4, 10, [3, successes], [10, total])


def test_assignments_preserve_control_order_and_check_missingness_by_arm():
    visits = pd.DataFrame({"arm": list("ABAB"), "clicked": [0, 1, 1, 1]})
    table, split_p = ab.check_assignments(visits, "arm", "clicked", "B", "A")
    assert table.index.tolist() == ["B", "A"]
    assert table["rate"].tolist() == [1.0, 0.5]
    assert split_p == 1.0
    boolean_arms = visits.assign(arm=visits["arm"].eq("B"))
    table, _ = ab.check_assignments(boolean_arms, "arm", "clicked", True, False)
    assert table["rate"].tolist() == [1.0, 0.5]
    visits["clicked"] = [np.nan, 1, 1, np.nan]
    with pytest.raises(ValueError, match="A: 1 of 2, B: 1 of 2"):
        ab.check_assignments(visits, "arm", "clicked", "A", "B")


def test_assignments_reject_invalid_groups_duplicate_visitors_and_failed_split():
    visits = pd.DataFrame({"arm": list("AB"), "clicked": [0, 1], "visitor": [1, 1]})
    with pytest.raises(ValueError, match="distinct"):
        ab.check_assignments(visits, "arm", "clicked", "A", "A")
    with pytest.raises(ValueError, match="repeated"):
        ab.check_assignments(visits, "arm", "clicked", "A", "B", visitor_id="visitor")
    for bad in ("C", None):
        with pytest.raises(ValueError, match="unexpected"):
            ab.check_assignments(visits.assign(arm=["A", bad]), "arm", "clicked", "A", "B")
    with pytest.raises(ValueError, match="no visitors"):
        ab.check_assignments(visits.head(1), "arm", "clicked", "A", "B")
    with pytest.raises(ValueError, match="0 and 1"):
        ab.check_assignments(visits.assign(clicked=[0, 2]), "arm", "clicked", "A", "B")
    imbalanced = pd.DataFrame({"arm": ["A"] * 100 + ["B"], "clicked": 0})
    with pytest.raises(ValueError, match="Split check failed"):
        ab.check_assignments(imbalanced, "arm", "clicked", "A", "B")


def test_peeking_raises_false_alarms_and_one_look_does_not():
    result = ab.peeking_simulation(rate=0.1, n_per_group=4_000, looks=10, runs=1_000)
    assert 0.02 < result["false_alarms_one_look"] < 0.08
    assert result["false_alarms_peeking"] > 2 * result["false_alarms_one_look"]
    assert np.all(np.diff(result["by_look"]) >= 0)
    assert result["by_look"][-1] == result["false_alarms_peeking"]


def test_detectable_lift_stops_when_no_lift_fits_below_100_percent():
    with pytest.raises(ValueError, match="Use more visitors"):
        ab.detectable_lift(0.90, 5)
    with pytest.raises(ValueError, match="Use more visitors"):
        ab.detectable_lift(0.80, 5)
    assert 0 < ab.detectable_lift(0.90, 5_000) < 0.10


@pytest.mark.parametrize(
    ("call", "named"),
    [
        (lambda: ab.sample_size(0.1, 0.95), "baseline \\+ lift"),
        (lambda: ab.sample_size(1.2, 0.01), "baseline"),
        (lambda: ab.sample_size(0.1, 0.01, alpha=1.5), "alpha"),
        (lambda: ab.sample_size(0.1, 0.01, power=0), "power"),
        (lambda: ab.sample_size(0.1, 0), "nonzero lift"),
        (lambda: ab.sample_size(0.1, 0.01, power=0.01), "power above alpha"),
        (lambda: ab.detectable_lift(1.5, 100), "baseline"),
        (lambda: ab.detectable_lift(0.1, 0), "n_per_group"),
        (lambda: ab.detectable_lift(0.1, 100, ratio=0), "ratio"),
    ],
)
def test_planning_inputs_out_of_range_give_a_plain_error(call, named):
    with pytest.raises(ValueError, match=named):
        call()


def test_detectable_lift_uses_the_real_group_sizes():
    equal = ab.detectable_lift(0.10, 1_000)
    uneven = ab.detectable_lift(0.10, 1_000, ratio=9)
    assert uneven < equal  # 9,000 visitors in the second group catch a smaller lift
    assert uneven == pytest.approx(ab.detectable_lift(0.10, 9_000, ratio=1 / 9))
    assert ab.detectable_lift(0.10, 1_000, ratio=1.0) == equal
