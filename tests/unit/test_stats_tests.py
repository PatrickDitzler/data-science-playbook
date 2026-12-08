from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from statsmodels.stats.multicomp import pairwise_tukeyhsd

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
    goodness = st.chi_square_gof(pd.Series([30, 10, 10, 10]))
    assert goodness.effect_size == pytest.approx(np.sqrt(1 / 3))

    # groups of 3 and 5 (means 2 and 6, overall 4.5): between 30, total 42
    df = pd.DataFrame({"g": ["a"] * 3 + ["b"] * 5, "y": [1, 2, 3, 4, 5, 6, 7, 8]})
    assert st.one_way_anova(df, "g", "y").effect_size == pytest.approx(30 / 42)
    kruskal = st.kruskal_wallis(df, "g", "y")
    assert kruskal.effect_size == pytest.approx(kruskal.statistic / (len(df) - 1))

    # every value in a is above every value in b, so the rank-biserial r is 1
    assert st.mann_whitney([3, 4, 5], [1, 2]).effect_size == pytest.approx(1.0)
