from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests

from dskit.data import synthetic
from dskit.stats import tests as st


@pytest.fixture
def penguins():
    return synthetic.make("penguins", n=200)


@pytest.fixture
def tips():
    df = synthetic.make("tips", n=200)
    df["tip_pct"] = df["tip"] / df["total_bill"] * 100
    return df


def test_one_sample_t(tips):
    result = st.one_sample_t(tips["tip_pct"], 15, name="tip percentage")
    reference = stats.ttest_1samp(tips["tip_pct"], 15)
    assert np.isclose(result.statistic, reference.statistic)
    assert np.isclose(result.p_value, reference.pvalue)
    tip_pct = tips["tip_pct"]
    assert np.isclose(result.effect_size, (tip_pct.mean() - 15) / tip_pct.std(ddof=1))
    assert "tip percentage" in result.conclusion
    assert "Cohen's d" in str(result)


def test_two_sample_t_and_cohens_d(penguins):
    gentoo = penguins.loc[penguins["species"] == "Gentoo", "body_mass_g"]
    adelie = penguins.loc[penguins["species"] == "Adelie", "body_mass_g"]
    result = st.two_sample_t(gentoo, adelie, labels=("Gentoo", "Adelie"))
    reference = stats.ttest_ind(gentoo, adelie, equal_var=False)
    assert np.isclose(result.statistic, reference.statistic)
    assert result.significant and result.effect_size > 0.8
    assert result.conclusion.startswith("Gentoo has a higher mean")
    assert "p < 0.001" in result.conclusion and "," in result.conclusion  # 5,076-style means
    assert st.two_sample_t(gentoo, adelie, equal_var=True).test.startswith("Student")
    assert np.isclose(st.cohens_d([1, 2, 3], [1, 2, 3]), 0.0)


def test_paired_t(tips):
    standard = tips["total_bill"] * 0.15
    result = st.paired_t(tips["tip"], standard, labels=("actual tip", "15% tip"))
    reference = stats.ttest_rel(tips["tip"], standard)
    assert np.isclose(result.statistic, reference.statistic)
    differences = tips["tip"] - standard
    assert np.isclose(result.effect_size, differences.mean() / differences.std(ddof=1))


@pytest.mark.parametrize("compare", [st.paired_t, st.wilcoxon_signed_rank])
def test_paired_tests_reject_misaligned_rows_and_broadcasting(compare):
    with pytest.raises(ValueError, match="equal length"):
        compare([1, 2, 3], [0])
    with pytest.raises(ValueError, match="equal length"):
        compare([[1], [2], [3]], [0, 1, 4])
    with pytest.raises(ValueError, match="indexes"):
        compare(pd.Series([1, 2]), pd.Series([3, 4], index=[1, 0]))
    result = compare([1, 2, np.nan, 3], [0, np.nan, 2, 5])
    assert result.p_value == pytest.approx(compare([1, 3], [0, 5]).p_value)


def test_rank_based_two_group_tests(penguins, tips):
    gentoo = penguins.loc[penguins["species"] == "Gentoo", "flipper_length_mm"]
    adelie = penguins.loc[penguins["species"] == "Adelie", "flipper_length_mm"]
    result = st.mann_whitney(gentoo, adelie)
    assert np.isclose(result.p_value, stats.mannwhitneyu(gentoo, adelie).pvalue)
    assert 0.5 < result.effect_size <= 1
    standard = tips["total_bill"] * 0.15
    signed_rank = st.wilcoxon_signed_rank(tips["tip"], standard)
    assert np.isclose(signed_rank.p_value, stats.wilcoxon(tips["tip"] - standard).pvalue)
    assert -1 <= signed_rank.effect_size <= 1


def test_chi_square_gof(tips):
    result = st.chi_square_gof(tips["day"])
    counts = tips["day"].value_counts().sort_index()
    assert np.isclose(result.statistic, stats.chisquare(counts).statistic)
    assert result.details["df"] == 3
    # supplying the true shares as expected proportions gives a perfect fit
    perfect = st.chi_square_gof(counts, counts / counts.sum())
    assert np.isclose(perfect.statistic, 0) and not perfect.significant


def test_chi_square_independence_and_cramers_v(penguins):
    result = st.chi_square_independence(penguins, "species", "island")
    table = pd.crosstab(penguins["species"], penguins["island"])
    reference = stats.chi2_contingency(table, correction=False)
    assert np.isclose(result.statistic, reference.statistic)
    assert np.isclose(result.effect_size, stats.contingency.association(table, method="cramer"))
    assert result.significant
    assert st.cramers_v([[10, 0], [0, 10]]) == pytest.approx(1.0)


def test_anova_tukey_kruskal(penguins):
    result = st.one_way_anova(penguins, "species", "flipper_length_mm")
    groups = [group["flipper_length_mm"].to_numpy() for _, group in penguins.groupby("species")]
    assert np.isclose(result.statistic, stats.f_oneway(*groups).statistic)
    assert 0 < result.effect_size < 1

    tukey = st.tukey_hsd(penguins, "species", "flipper_length_mm")
    assert len(tukey) == 3
    reference = pairwise_tukeyhsd(penguins["flipper_length_mm"], penguins["species"])
    header, *body = reference.summary().data
    reference_table = pd.DataFrame(body, columns=header)
    row = tukey.query("group_a == 'Adelie' and group_b == 'Chinstrap'").iloc[0]
    reference_row = reference_table.query("group1 == 'Adelie' and group2 == 'Chinstrap'").iloc[0]
    assert np.isclose(-row["mean_diff"], reference_row["meandiff"], atol=1e-3)
    assert row["ci_low"] < row["mean_diff"] < row["ci_high"]

    kruskal = st.kruskal_wallis(penguins, "species", "flipper_length_mm")
    assert np.isclose(kruskal.statistic, stats.kruskal(*groups).statistic)


def test_assumption_checks(penguins):
    normality = st.normality_by_group(penguins, "species", "bill_length_mm")
    assert set(normality.index) == {"Adelie", "Gentoo", "Chinstrap"}
    assert normality["p_value"].between(0, 1).all()
    whole = st.normality_by_group(penguins, None, "bill_length_mm")
    assert list(whole.index) == ["all"]
    levene = st.equal_variance(penguins, "species", "bill_length_mm")
    groups = [group["bill_length_mm"] for _, group in penguins.groupby("species")]
    assert np.isclose(levene.statistic, stats.levene(*groups, center="median").statistic)
    assert levene.effect_size >= 1


def test_compare_groups_and_tables(penguins):
    out = st.compare_groups(penguins, "species", "body_mass_g")
    assert out["chosen"].test in {"one-way ANOVA", "Kruskal-Wallis"}
    assert "posthoc" in out
    two = st.compare_groups(penguins, "sex", "body_mass_g")
    assert two["chosen"].test in {"Welch two-sample t", "Mann-Whitney U"}
    with pytest.raises(ValueError):
        st.compare_groups(penguins.assign(one="x"), "one", "body_mass_g")
    table = st.results_table([out["chosen"], two["chosen"]])
    assert {"p_value", "effect_size", "conclusion"} <= set(table.columns)
    assert len(st.decision_table()) == 6


def test_effect_sizes_match_hand_worked_values():
    """Small inputs worked out by hand, so a wrong formula cannot hide behind a range check."""
    # means 4 and 3; pooled variance (2 * 4 + 4 * 2.5) / 6 = 3, so d = 1 / sqrt(3)
    assert st.cohens_d([2, 4, 6], [1, 2, 3, 4, 5]) == pytest.approx(1 / np.sqrt(3))
    assert "medium" in st.two_sample_t([2, 4, 6], [1, 2, 3, 4, 5]).conclusion

    # differences 1, 2, 3, 4, -5: positive ranks sum to 10, negative to 5, so r = 5 / 15
    signed_rank = st.wilcoxon_signed_rank([2, 4, 6, 8, 0], [1, 2, 3, 4, 5])
    assert signed_rank.effect_size == pytest.approx(1 / 3)
    swapped = st.wilcoxon_signed_rank([1, 2, 3, 4, 5], [2, 4, 6, 8, 0])
    assert swapped.effect_size == pytest.approx(-1 / 3)

    # counts 30, 10, 10, 10 against 15 each: chi-square 20, n 60, so w = sqrt(1 / 3)
    goodness = st.chi_square_gof(pd.Series([30, 10, 10, 10], index=list("abcd")), as_counts=True)
    assert goodness.effect_size == pytest.approx(np.sqrt(1 / 3))

    # groups of 3 and 5 (means 2 and 6, overall 4.5): between 30, total 42
    df = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 5, "y": [1, 2, 3, 4, 5, 6, 7, 8]})
    assert st.one_way_anova(df, "g", "y").effect_size == pytest.approx(30 / 42)
    kruskal = st.kruskal_wallis(df, "g", "y")
    assert kruskal.effect_size == pytest.approx(kruskal.statistic / (len(df) - 1))

    # every value in a is above every value in b, so the rank-biserial r is 1
    assert st.mann_whitney([3, 4, 5], [1, 2]).effect_size == pytest.approx(1.0)


def test_sentence_keeps_each_number_next_to_its_label():
    rng = np.random.default_rng(0)
    low, high = rng.normal(3, 1, 40), rng.normal(22, 1, 40)
    t_test = st.two_sample_t(low, high, labels=("Control", "Treatment"))
    assert t_test.conclusion.startswith("Treatment has a higher mean than Control")
    assert f"({np.mean(high):,.3g} vs {np.mean(low):,.3g})" in t_test.conclusion
    ranks = st.mann_whitney(low, high, labels=("Control", "Treatment"))
    assert ranks.conclusion.startswith("Values in Treatment tend to be larger than in Control")
    assert f"(medians {np.median(high):,.3g} vs {np.median(low):,.3g})" in ranks.conclusion


def test_one_sided_test_says_so_in_the_sentence():
    x = [4.5, 5.0, 5.2, 4.8, 5.1]
    one_sided = st.one_sample_t(x, 6, alternative="greater")
    assert "one-sided" in one_sided.conclusion and '"greater"' in one_sided.conclusion
    assert "tested direction" in one_sided.conclusion
    assert "differs from" not in one_sided.conclusion
    assert "one-sided" not in st.one_sample_t(x, 6).conclusion
    for result in (
        st.two_sample_t(x, [6, 7, 8, 9], alternative="greater"),
        st.paired_t(x, [6, 7, 8, 9, 11], alternative="less"),
        st.mann_whitney(x, [6, 7, 8, 9], alternative="greater"),
        st.wilcoxon_signed_rank(x, [6, 7, 8, 9, 11], alternative="less"),
    ):
        assert "one-sided" in result.conclusion


def test_chi_square_gof_reads_plain_number_series_as_raw_values():
    raw = st.chi_square_gof(pd.Series([1, 2, 3, 1, 2]))
    assert raw.details["df"] == 2
    assert raw.statistic == pytest.approx(st.chi_square_gof(list("abcab")).statistic)


def test_chi_square_gof_filtered_rows_and_explicit_counts():
    filtered = pd.Series([1, 1, 2, 2], index=[1, 3, 4, 8])
    assert st.chi_square_gof(filtered).statistic == 0
    assert st.chi_square_gof(filtered.value_counts()).statistic == 0
    counts = st.chi_square_gof(filtered, as_counts=True)
    assert counts.statistic == pytest.approx(2 / 3)
    assert "below 5" in counts.conclusion


@pytest.mark.parametrize("index", [list("abcd"), pd.CategoricalIndex(list("abcd"))])
def test_chi_square_gof_requires_a_choice_for_ambiguous_row_ids(index):
    answers = pd.Series([1, 1, 2, 2], index=index, name="response")
    with pytest.raises(ValueError, match="as_counts=False.*as_counts=True"):
        st.chi_square_gof(answers)
    assert st.chi_square_gof(answers, as_counts=False).statistic == 0
    assert st.chi_square_gof(answers, as_counts=True).statistic == pytest.approx(2 / 3)
    counts = pd.Series(list("abca")).value_counts().reindex(list("abc"))
    assert st.chi_square_gof(counts).statistic == pytest.approx(0.5)


@pytest.mark.parametrize("counts", [[], [1], [0, 0], [-1, 4], [2.5, 3.5], [2, np.nan]])
def test_chi_square_gof_rejects_invalid_counts(counts):
    with pytest.raises(ValueError):
        st.chi_square_gof(counts, as_counts=True)


@pytest.mark.parametrize("shares", [[0, 1], [-1, 2], [np.nan, 1], [1, np.inf]])
def test_chi_square_gof_rejects_invalid_shares(shares):
    with pytest.raises(ValueError, match="expected share"):
        st.chi_square_gof(["a", "b"], shares)


def test_chi_square_gof_expected_shares_as_a_list_or_with_an_unseen_category():
    counts = pd.Series({"a": 50, "b": 30, "c": 20})
    by_position = st.chi_square_gof(counts, [0.5, 0.3, 0.2], as_counts=True)
    assert by_position.statistic == pytest.approx(0.0) and by_position.p_value == pytest.approx(1)
    with pytest.raises(ValueError, match="one share per category"):
        st.chi_square_gof(counts, [0.5, 0.5], as_counts=True)

    # "c" was expected 20 times and never seen: chi-square of [50, 50, 0] against [40, 40, 20]
    unseen = st.chi_square_gof(["a"] * 50 + ["b"] * 50, {"a": 0.4, "b": 0.4, "c": 0.2})
    assert unseen.statistic == pytest.approx(25.0)
    assert unseen.details["df"] == 2 and unseen.significant
    with pytest.raises(ValueError, match="no expected share"):
        st.chi_square_gof(counts, {"a": 0.5, "b": 0.5}, as_counts=True)


def _three_groups(rng, sizes, spreads, means=(0, 0, 0)):
    return pd.DataFrame({
        "g": np.repeat(["a", "b", "c"], sizes),
        "y": np.concatenate([
            rng.normal(mean, spread, size)
            for mean, spread, size in zip(means, spreads, sizes, strict=True)
        ]),
    })  # fmt: skip


def test_welch_anova_matches_statsmodels_and_is_chosen_for_unequal_spread():
    from statsmodels.stats.oneway import anova_oneway

    df = _three_groups(np.random.default_rng(1), (20, 60, 60), (6, 1, 1), (1, 0, 0))
    result = st.welch_anova(df, "g", "y")
    reference = anova_oneway([part["y"].to_numpy() for _, part in df.groupby("g")],
                             use_var="unequal")  # fmt: skip
    assert result.test == "Welch's ANOVA"
    assert result.statistic == pytest.approx(reference.statistic)
    assert result.p_value == pytest.approx(reference.pvalue)
    assert result.effect_size == pytest.approx(st.one_way_anova(df, "g", "y").effect_size)

    out = st.compare_groups(df, "g", "y")
    assert out["equal_variance"].significant
    assert out["normality"]["looks_normal"].all()
    assert out["chosen"].test == "Welch's ANOVA"
    assert out["alternative"].test == "Kruskal-Wallis"
    assert "Tukey" in out["posthoc_note"] and "equal spread" in out["posthoc_note"]
    _check_holm_pairs(df, out["posthoc"], ranks=False)


def test_compare_groups_keeps_ranks_for_skewed_groups_and_plain_anova_has_no_note():
    rng = np.random.default_rng(2)
    skewed = pd.DataFrame({"g": np.repeat(["a", "b", "c"], 25), "y": rng.lognormal(0, 1.5, 75)})
    out = st.compare_groups(skewed, "g", "y")
    assert out["chosen"].test == "Kruskal-Wallis"
    assert "Kruskal-Wallis" in out["posthoc_note"]
    _check_holm_pairs(skewed, out["posthoc"], ranks=True)

    even = _three_groups(np.random.default_rng(3), (40, 40, 40), (1, 1, 1))
    out = st.compare_groups(even, "g", "y")
    assert out["chosen"].test == "one-way ANOVA"
    assert "posthoc_note" not in out
    pd.testing.assert_frame_equal(out["posthoc"], st.tukey_hsd(even, "g", "y"))


def _check_holm_pairs(df, table, *, ranks):
    groups = {name: group["y"] for name, group in df.groupby("g")}
    expected = []
    for pair in table.itertuples():
        a, b = groups[pair.group_a], groups[pair.group_b]
        if ranks:
            test = stats.mannwhitneyu(a, b)
            assert pair.rank_biserial_r == pytest.approx(2 * test.statistic / (len(a) * len(b)) - 1)
        else:
            test = stats.ttest_ind(a, b, equal_var=False)
            assert pair.mean_diff == pytest.approx(a.mean() - b.mean())
        expected.append(test.pvalue)
    assert len(expected) == 3
    assert np.allclose(table["p_value"], expected)
    assert np.allclose(table["p_adj"], multipletests(expected, method="holm")[1])


def test_group_too_small_to_test_is_not_called_not_normal():
    df = pd.DataFrame({"g": ["a", "a", "b", "b", "b", "b"], "y": [1.0, 2.0, 3.0, 4.5, 5.0, 7.0]})
    table = st.normality_by_group(df, "g", "y")
    assert pd.isna(table.loc["a", "looks_normal"])
    assert table.loc["b", "looks_normal"] in (True, False)
    # compare_groups still runs, and counts the untested group as not normal enough
    assert st.compare_groups(df, "g", "y")["chosen"].test == "Mann-Whitney U"


@pytest.mark.parametrize("compare", [st.equal_variance, st.compare_groups])
def test_undefined_levene_check_cannot_support_equal_spread(compare):
    df = pd.DataFrame({"g": list("aabb"), "y": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="Levene's test is undefined"):
        compare(df, "g", "y")


def test_constant_values_have_no_normality_result():
    df = pd.DataFrame({"y": [7, 7, 7]})
    check = st.normality_by_group(df, None, "y")
    assert pd.isna(check.loc["all", "looks_normal"])
    assert pd.isna(check.loc["all", "p_value"])


def test_undefined_p_value_never_produces_a_decision():
    with pytest.raises(ValueError, match="valid p-value"):
        st._decide(np.nan, 0.05, "Yes", "No", "small")
    result = st.HypothesisResult("test", 0.0, np.nan, 0.0, "effect", "")
    with pytest.raises(ValueError, match="valid p-value"):
        _ = result.significant


def test_normality_sampling_uses_the_fixed_seed(monkeypatch):
    from dskit import settings

    df = pd.DataFrame({"y": np.random.default_rng(4).normal(size=6_000)})
    first = st.normality_by_group(df, None, "y")["p_value"].iloc[0]
    monkeypatch.setattr(settings, "SEED", settings.SEED + 1)
    assert st.normality_by_group(df, None, "y")["p_value"].iloc[0] != first


def test_no_spread_or_too_few_values_give_a_plain_error():
    with pytest.raises(ValueError, match="no spread"):
        st.one_sample_t([2, 2, 2, 2], 1)
    with pytest.raises(ValueError, match="at least 2"):
        st.one_sample_t([2], 1)
    with pytest.raises(ValueError, match="no spread"):
        st.two_sample_t([1, 1, 1], [2, 2, 2])
    with pytest.raises(ValueError, match="at least 2"):
        st.cohens_d([1], [2])
    with pytest.raises(ValueError, match="no spread"):
        st.paired_t([1, 2, 3], [0, 1, 2])
    same = pd.DataFrame({"g": list("aabbcc"), "y": [5.0] * 6})
    with pytest.raises(ValueError, match="no spread"):
        st.one_way_anova(same, "g", "y")
    one_level = pd.DataFrame({"r": list("abab"), "c": ["x"] * 4})
    with pytest.raises(ValueError, match="at least 2"):
        st.chi_square_independence(one_level, "r", "c")


def test_effect_size_that_cannot_be_worked_out_is_not_called_large():
    assert st._magnitude(float("nan"), st.D_CUTOFFS) == "undefined"
    assert st._magnitude(float("inf"), st.D_CUTOFFS) == "undefined"
    sentence = st._decide(0.5, 0.05, "Yes", "No", "undefined")
    assert "undefined" in sentence and "large" not in sentence


def test_wilcoxon_counts_zero_pairs_in_the_median_and_stops_when_all_are_zero():
    before = [5, 5, 5, 5, 5, 5, 6, 7, 8, 9, 10, 11]
    after = [5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 5]  # differences: six 0s, then 1 to 6
    result = st.wilcoxon_signed_rank(before, after)
    assert "median difference 0.5)" in result.conclusion
    assert result.details == {"n_nonzero_pairs": 6, "n_zero_pairs": 6}
    with pytest.raises(ValueError, match="equal in all 3"):
        st.wilcoxon_signed_rank([1, 2, 3], [1, 2, 3])


def test_chi_square_independence_warns_about_small_expected_counts():
    small = pd.DataFrame({"r": list("aaaabbbb") + ["a"], "c": list("xxxyyyyx") + ["x"]})
    result = st.chi_square_independence(small, "r", "c", alpha=0.5)
    assert result.details["share_expected_below_5"] > 0.2
    assert "expected counts are below 5" in result.conclusion
    big = pd.DataFrame({"r": list("ab") * 100, "c": list("xxyy") * 50})
    assert "below 5" not in st.chi_square_independence(big, "r", "c").conclusion


def test_cramers_v_label_allows_for_the_size_of_the_table():
    # 5 by 5 table: V is about 0.25, which is Cohen's w of about 0.5, his "large"
    table = np.full((5, 5), 10) + np.eye(5, dtype=int) * 18
    rows = [(r, c) for r in range(5) for c in range(5) for _ in range(table[r, c])]
    df = pd.DataFrame(rows, columns=["r", "c"])
    result = st.chi_square_independence(df, "r", "c")
    assert 0.2 < result.effect_size < 0.3
    assert result.effect_size * 2 >= 0.5
    assert "The effect is large." in result.conclusion
