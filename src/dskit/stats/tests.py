"""Common hypothesis tests with effect sizes and a plain-English conclusion.

A hypothesis test asks how surprising your data would be if there were no real difference.
Each test returns a :class:`HypothesisResult`. It holds the test statistic, the p-value
(how surprising the data would be if there were no real difference), an effect size
(how big the difference is), and one sentence on what the result means.
SciPy runs the tests. This module adds the effect sizes.

Effect sizes used:

* t-tests: Cohen's d (one-sample and two-sample) and d_z (paired).
* Mann-Whitney and Wilcoxon: rank-biserial correlation.
* chi-square goodness of fit: Cohen's w; independence: Cramer's V.
* one-way ANOVA and Welch's ANOVA: eta squared; Kruskal-Wallis: epsilon squared.

The size labels (negligible, small, medium, large) are rough conventions with fixed
cut-offs. Two effect sizes on the same data can get different labels. An effect size
that cannot be worked out is labeled undefined.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.oneway import anova_oneway

from dskit import settings


@dataclass
class HypothesisResult:
    """Outcome of one hypothesis test."""

    test: str
    statistic: float
    p_value: float
    effect_size: float
    effect_name: str
    conclusion: str
    alpha: float = 0.05
    details: dict = field(default_factory=dict)

    @property
    def significant(self) -> bool:
        """Return True when the p-value is below ``alpha``."""
        _check_p_values(self.p_value, self.alpha)
        return self.p_value < self.alpha

    def to_series(self) -> pd.Series:
        """Return the result as one row, without ``details``."""
        row = asdict(self)
        row.pop("details")
        return pd.Series(row)

    def __str__(self) -> str:
        return (
            f"{self.test}: statistic = {self.statistic:.3f}, {_fmt_p(self.p_value)}, "
            f"{self.effect_name} = {self.effect_size:.3f}\n  {self.conclusion}"
        )


def results_table(results: list[HypothesisResult]) -> pd.DataFrame:
    """Return several results in one table, one row per test."""
    return pd.DataFrame([result.to_series() for result in results]).set_index("test")


# Helpers


def _check_p_values(values, alpha: float) -> None:
    """An undefined p-value cannot support either side of a decision."""
    p = np.asarray(values)
    if not np.all(np.isfinite(p) & (p >= 0) & (p <= 1)):
        raise ValueError("The test gave no valid p-value. Check the sample sizes and spread.")
    if not 0 < alpha < 1:
        raise ValueError("Alpha must be between 0 and 1. Enter 0.05 for 5%.")


def _fmt_p(p_value: float) -> str:
    """Return the p-value as text, such as ``p < 0.001`` or ``p = 0.042``."""
    return "p < 0.001" if p_value < 0.001 else f"p = {p_value:.3f}"


def _num(value: float) -> str:
    """Return a number as text: commas for big values, 3 significant digits otherwise."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def _clean(values) -> np.ndarray:
    """Return ``values`` as a float array with missing values dropped."""
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or np.isinf(values).any():
        raise ValueError("Pass one column of finite measurements. Check for infinite values.")
    return values[~np.isnan(values)]


def _pairs(before, after) -> tuple[np.ndarray, np.ndarray]:
    """Keep complete pairs only. Reject mismatches before NumPy can repeat a single row."""
    if (
        isinstance(before, pd.Series)
        and isinstance(after, pd.Series)
        and not before.index.equals(after.index)
    ):
        raise ValueError("Paired rows have different indexes. Match both columns by ID first.")
    a, b = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if a.ndim != 1 or a.shape != b.shape:
        raise ValueError("Paired tests need two columns of equal length. Match the rows by ID.")
    if np.isinf(a).any() or np.isinf(b).any():
        raise ValueError("Paired tests need finite measurements. Check for infinite values.")
    keep = ~(np.isnan(a) | np.isnan(b))
    return a[keep], b[keep]


def _magnitude(value: float, cutoffs: tuple[float, float, float]) -> str:
    """Return the size label of an effect: negligible, small, medium, or large."""
    if not np.isfinite(value):
        return "undefined"
    size = abs(value)
    small, medium, large = cutoffs
    if size < small:
        return "negligible"
    if size < medium:
        return "small"
    if size < large:
        return "medium"
    return "large"


# The usual rule-of-thumb cut-offs for small, medium, and large effects
# (from Jacob Cohen).
D_CUTOFFS = (0.2, 0.5, 0.8)
R_CUTOFFS = (0.1, 0.3, 0.5)
ETA_CUTOFFS = (0.01, 0.06, 0.14)


def _decide(
    p_value: float, alpha: float, if_sig: str, if_not: str, size: str,
    alternative: str = "two-sided",
) -> str:  # fmt: skip
    """Return the conclusion sentence, with the p-value, the cut-off, and the effect size.

    A one-sided test gets a note, because its p-value says nothing about the other direction.
    """
    _check_p_values(p_value, alpha)
    if alternative != "two-sided":
        if_not = "The data do not establish a difference in the tested direction"
    if size == "undefined":
        effect = "The effect size is undefined for this data."
    elif p_value < alpha:
        effect = f"The effect is {size}."
    else:
        effect = f"The effect seen is {size}."
    if p_value < alpha:
        sentence = f"{if_sig} ({_fmt_p(p_value)}, below the {alpha} cut-off). {effect}"
    else:
        sentence = f"{if_not} ({_fmt_p(p_value)}, not below the {alpha} cut-off). {effect}"
    if alternative != "two-sided":
        sentence += (
            f' This test was one-sided ("{alternative}"): it looked for a difference in that '
            "direction only, so it cannot show one in the other direction."
        )
    return sentence


def _need_spread(values: np.ndarray, what: str) -> None:
    """Stop with a plain message when ``values`` cannot give a spread."""
    if len(values) < 2:
        raise ValueError(
            f"{what} has {len(values)} value(s) after missing ones are dropped. A spread needs "
            "at least 2, so the test cannot run. Pass more data."
        )
    if np.ptp(values) == 0:
        raise ValueError(
            f"{what} holds the same value {len(values)} times, so it has no spread and the test "
            "and its effect size are undefined. Compare the values by eye instead."
        )


# t-tests: compare means


def one_sample_t(
    x, popmean: float, alpha: float = 0.05, alternative: str = "two-sided", name: str = "mean"
) -> HypothesisResult:
    """Test whether the mean of ``x`` differs from ``popmean``. Effect size: Cohen's d."""
    x = _clean(x)
    _need_spread(x, f"The {name} data")
    outcome = stats.ttest_1samp(x, popmean, alternative=alternative)
    d = (x.mean() - popmean) / x.std(ddof=1)
    direction = "above" if x.mean() > popmean else "below"
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"The {name} ({_num(x.mean())}) is {direction} {popmean:g}",
        f"No evidence that the {name} ({_num(x.mean())}) differs from {popmean:g}",
        _magnitude(d, D_CUTOFFS), alternative,
    )  # fmt: skip
    return HypothesisResult("one-sample t", float(outcome.statistic), float(outcome.pvalue),
                            float(d), "Cohen's d", conclusion, alpha,
                            {"n": len(x), "mean": x.mean(), "df": len(x) - 1})  # fmt: skip


def cohens_d(a, b) -> float:
    """Return the gap between two means, in standard deviations (the typical spread)."""
    a, b = _clean(a), _clean(b)
    n_a, n_b = len(a), len(b)
    if min(n_a, n_b) < 2:
        raise ValueError(
            f"The groups have {n_a} and {n_b} value(s) after missing ones are dropped. Each "
            "needs at least 2 to give a spread. Pass more data."
        )
    pooled_variance = ((n_a - 1) * a.var(ddof=1) + (n_b - 1) * b.var(ddof=1)) / (n_a + n_b - 2)
    if pooled_variance == 0:
        raise ValueError(
            "Each group holds one repeated value, so there is no spread to measure the gap "
            "against. Compare the two values by eye instead."
        )
    pooled = np.sqrt(pooled_variance)
    return float((a.mean() - b.mean()) / pooled)


def two_sample_t(
    a, b, equal_var: bool = False, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("group A", "group B"),
) -> HypothesisResult:  # fmt: skip
    """Test whether two separate groups have different means.

    Uses Welch's t-test, which does not assume equal spread, unless ``equal_var`` is True.
    """
    a, b = _clean(a), _clean(b)
    d = cohens_d(a, b)  # also stops when a group is too small or nothing varies
    outcome = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    # Keep each mean next to its own label when the order flips.
    means = (a.mean(), b.mean())
    if means[0] > means[1]:
        (higher, lower), (high_mean, low_mean) = labels, means
    else:
        (higher, lower), (high_mean, low_mean) = labels[::-1], means[::-1]
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"{higher} has a higher mean than {lower} ({_num(high_mean)} vs {_num(low_mean)})",
        f"No evidence of a difference in means between {labels[0]} and {labels[1]} "
        f"({_num(a.mean())} vs {_num(b.mean())})",
        _magnitude(d, D_CUTOFFS), alternative,
    )  # fmt: skip
    test = "Student two-sample t" if equal_var else "Welch two-sample t"
    return HypothesisResult(test, float(outcome.statistic), float(outcome.pvalue), d, "Cohen's d",
                            conclusion, alpha,
                            {"n_a": len(a), "n_b": len(b), "mean_a": a.mean(),
                             "mean_b": b.mean()})  # fmt: skip


def paired_t(
    before, after, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("first", "second"),
) -> HypothesisResult:  # fmt: skip
    """Test whether paired measurements, such as before and after, differ on average.

    Effect size: d_z, the mean difference divided by the spread of the differences.
    """
    before, after = _pairs(before, after)
    differences = before - after
    _need_spread(differences, f"The list of differences between {labels[0]} and {labels[1]}")
    outcome = stats.ttest_rel(before, after, alternative=alternative)
    dz = differences.mean() / differences.std(ddof=1)
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"On average {labels[0]} differs from {labels[1]} by {_num(differences.mean())}",
        f"No evidence that {labels[0]} and {labels[1]} differ on average "
        f"(mean difference {_num(differences.mean())})",
        _magnitude(dz, D_CUTOFFS), alternative,
    )  # fmt: skip
    return HypothesisResult("paired t", float(outcome.statistic), float(outcome.pvalue),
                            float(dz), "d_z", conclusion, alpha,
                            {"n_pairs": len(differences),
                             "mean_difference": differences.mean()})  # fmt: skip


# Rank-based tests: they replace each value by its place in sorted order (its rank).
# That compares order, not means, so outliers and lopsided data matter less.


def mann_whitney(
    a, b, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("group A", "group B"),
) -> HypothesisResult:  # fmt: skip
    """Run the rank-based version of the two-sample t-test. Effect size: rank-biserial r."""
    a, b = _clean(a), _clean(b)
    if not len(a) or not len(b):
        raise ValueError("Each group needs at least one measurement. Check for missing data.")
    outcome = stats.mannwhitneyu(a, b, alternative=alternative)
    r = 2 * outcome.statistic / (len(a) * len(b)) - 1  # P(a > b) - P(a < b)
    # Keep each median next to its own label when the order flips.
    medians = (np.median(a), np.median(b))
    if r > 0:
        (higher, lower), (high_median, low_median) = labels, medians
    else:
        (higher, lower), (high_median, low_median) = labels[::-1], medians[::-1]
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"Values in {higher} tend to be larger than in {lower} "
        f"(medians {_num(high_median)} vs {_num(low_median)})",
        f"No evidence that values in {labels[0]} and {labels[1]} differ "
        f"(medians {_num(medians[0])} vs {_num(medians[1])})",
        _magnitude(r, R_CUTOFFS), alternative,
    )  # fmt: skip
    return HypothesisResult("Mann-Whitney U", float(outcome.statistic), float(outcome.pvalue),
                            float(r), "rank-biserial r", conclusion, alpha)  # fmt: skip


def wilcoxon_signed_rank(
    before, after, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("first", "second"),
) -> HypothesisResult:  # fmt: skip
    """Run the rank-based version of the paired t-test. Effect size: rank-biserial r.

    Pairs with no difference take no part in the test, but they count toward the median
    difference in the sentence. ``details`` gives the number of each kind.
    """
    before, after = _pairs(before, after)
    all_differences = before - after
    differences = all_differences[all_differences != 0]
    if len(differences) == 0:
        raise ValueError(
            f"{labels[0]} and {labels[1]} are equal in all {len(all_differences)} pair(s) with "
            "data, so there is no difference to rank and the test cannot run. Check that you "
            "passed two different columns."
        )
    outcome = stats.wilcoxon(differences, alternative=alternative)
    ranks = stats.rankdata(np.abs(differences))
    r = (ranks[differences > 0].sum() - ranks[differences < 0].sum()) / ranks.sum()
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"{labels[0]} tends to be {'larger' if r > 0 else 'smaller'} than {labels[1]} "
        f"(median difference {_num(np.median(all_differences))})",
        f"No evidence of a systematic difference between {labels[0]} and {labels[1]}",
        _magnitude(r, R_CUTOFFS), alternative,
    )  # fmt: skip
    return HypothesisResult("Wilcoxon signed-rank", float(outcome.statistic), float(outcome.pvalue),
                            float(r), "rank-biserial r", conclusion, alpha,
                            {"n_nonzero_pairs": len(differences),
                             "n_zero_pairs": len(all_differences) - len(differences)})  # fmt: skip


# Chi-square tests: compare counts in categories


def chi_square_gof(
    observed, expected_proportions=None, alpha: float = 0.05, *, as_counts: bool | None = None
) -> HypothesisResult:
    """Test whether category counts match the shares you expect.

    With no ``expected_proportions``, every category is expected to be equally common.
    Use ``as_counts=True`` for counts and ``as_counts=False`` for raw observations.
    By default, the ``count`` Series from ``value_counts()`` holds counts. Numeric
    row indexes, including those left after filtering, indicate observations.
    For other unique labels such as respondent IDs, specify ``as_counts`` explicitly.

    ``expected_proportions`` can be a dict or Series keyed by category, or a plain list in
    the same order as the counts. A keyed category that was never seen counts as 0.
    Effect size: Cohen's w.
    """
    if as_counts is None:
        as_counts = _is_counts(observed)
    counts = observed if as_counts else pd.Series(observed).value_counts().sort_index()
    counts = pd.Series(counts, dtype=float)
    if (
        not counts.index.is_unique
        or not np.isfinite(counts).all()
        or (counts < 0).any()
        or (counts != np.floor(counts)).any()
    ):
        raise ValueError("Give each category one finite, nonnegative whole count.")
    n = counts.sum()
    if n <= 0:
        raise ValueError("No observations to compare. Check for missing data or all-zero counts.")
    if expected_proportions is None:
        probs = np.full(len(counts), 1 / len(counts))
    elif isinstance(expected_proportions, (dict, pd.Series)):
        shares = pd.Series(expected_proportions, dtype=float)
        unknown = [category for category in counts.index if category not in shares.index]
        if unknown:
            raise ValueError(
                f"The data has categories with no expected share: {unknown}. Add a share for "
                "each one to expected_proportions."
            )
        counts = counts.reindex(shares.index, fill_value=0.0)
        probs = shares.to_numpy()
    else:
        probs = np.asarray(expected_proportions, dtype=float)
        if probs.ndim != 1:
            raise ValueError("Give a list with one expected share per category.")
        if len(probs) != len(counts):
            raise ValueError(
                f"expected_proportions has {len(probs)} value(s) but the data has {len(counts)} "
                f"categories ({list(counts.index)}). Give one share per category, in that "
                "order, or pass a dict keyed by category."
            )
    if not counts.index.is_unique or len(counts) < 2:
        raise ValueError("A comparison needs at least two distinct categories. Check their labels.")
    if not np.isfinite(probs).all() or (probs <= 0).any():
        raise ValueError("Give a positive, finite expected share for each category.")
    if expected_proportions is not None:
        probs = probs / probs.sum()
    expected = probs * n
    outcome = stats.chisquare(counts.to_numpy(), expected)
    w = np.sqrt(outcome.statistic / n)
    conclusion = _decide(
        outcome.pvalue, alpha,
        "The category counts do not follow the expected proportions",
        "The category counts are consistent with the expected proportions",
        _magnitude(w, R_CUTOFFS),
    )  # fmt: skip
    if (expected < 5).any():
        conclusion += (
            " Some expected counts are below 5. The p-value may be unreliable. "
            "Consider an exact test for small counts."
        )
    table = pd.DataFrame({"observed": counts, "expected": expected})
    return HypothesisResult("chi-square goodness of fit", float(outcome.statistic),
                            float(outcome.pvalue), float(w), "Cohen's w", conclusion, alpha,
                            {"table": table, "df": len(counts) - 1})  # fmt: skip


def _is_counts(obj) -> bool:
    """Recognize pandas counts without treating unique respondent IDs as categories."""
    if not isinstance(obj, pd.Series) or not pd.api.types.is_numeric_dtype(obj):
        return False
    if isinstance(obj.index, pd.RangeIndex) or not obj.index.is_unique:
        return False
    if obj.name == "count":
        return True
    if not pd.api.types.is_numeric_dtype(obj.index.dtype):
        raise ValueError(
            "These labels could identify respondents or categories. Set as_counts=False "
            "for individual answers or as_counts=True for counts by category."
        )
    return False


def cramers_v(table) -> float:
    """Return the strength of link in a cross-tab, from 0 (no link) to 1 (perfect link)."""
    table = np.asarray(table, dtype=float)
    chi2 = stats.chi2_contingency(table, correction=False).statistic
    return float(np.sqrt(chi2 / (table.sum() * (min(table.shape) - 1))))


def chi_square_independence(
    df: pd.DataFrame, row: str, col: str, alpha: float = 0.05
) -> HypothesisResult:
    """Test whether two category columns are linked. Effect size: Cramer's V.

    The test skips the continuity correction so its statistic matches Cramer's V.
    The size label allows for the table's size: the cut-offs for V shrink as the smaller
    side of the table grows, so they match Cohen's cut-offs for w.
    """
    table = pd.crosstab(df[row], df[col])
    if min(table.shape) < 2:
        raise ValueError(
            f"The table of {row} by {col} has {table.shape[0]} row(s) and {table.shape[1]} "
            "column(s). A link needs at least 2 values in each column. Check for a column "
            "that holds one value only."
        )
    outcome = stats.chi2_contingency(table, correction=False)
    v = cramers_v(table)
    small_cells = float((outcome.expected_freq < 5).mean())
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"{row} and {col} are associated",
        f"No evidence of an association between {row} and {col}",
        _magnitude(v * np.sqrt(min(table.shape) - 1), R_CUTOFFS),
    )  # fmt: skip
    if small_cells > 0.2:
        conclusion += (
            f" Caution: {small_cells:.0%} of the expected counts are below 5, so this p-value "
            "is rough. Merge small categories, or for a 2 by 2 table use Fisher's exact test "
            "(scipy.stats.fisher_exact)."
        )
    return HypothesisResult("chi-square independence", float(outcome.statistic),
                            float(outcome.pvalue), v, "Cramer's V", conclusion, alpha,
                            {"table": table, "dof": int(outcome.dof),
                             "share_expected_below_5": small_cells})  # fmt: skip


# Three or more groups


def _groups(df: pd.DataFrame, group: str, value: str) -> dict:
    """Return the ``value`` array of each group, with missing rows dropped."""
    data = df[[group, value]].dropna()
    return {name: _clean(rows[value]) for name, rows in data.groupby(group, observed=True)}


def _eta_squared(groups: dict, value: str) -> float:
    """Return the share of the spread in ``value`` that the groups explain."""
    all_values = np.concatenate(list(groups.values()))
    total = ((all_values - all_values.mean()) ** 2).sum()
    if total == 0:
        raise ValueError(
            f"Every row has the same {value}, so there is no spread for the groups to explain "
            "and the test is undefined. Check that you passed the right column."
        )
    between = sum(
        len(values) * (values.mean() - all_values.mean()) ** 2 for values in groups.values()
    )
    return float(between / total)


def one_way_anova(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Test whether group means differ (analysis of variance, ANOVA).

    Effect size: eta squared, the share of the spread in ``value`` that the groups explain.
    """
    groups = _groups(df, group, value)
    eta2 = _eta_squared(groups, value)
    outcome = stats.f_oneway(*groups.values())
    all_values = np.concatenate(list(groups.values()))
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"Mean {value} differs between at least two {group} groups",
        f"No evidence that mean {value} differs between {group} groups",
        _magnitude(eta2, ETA_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("one-way ANOVA", float(outcome.statistic), float(outcome.pvalue),
                            float(eta2), "eta squared", conclusion, alpha,
                            {"k": len(groups), "n": len(all_values)})  # fmt: skip


def welch_anova(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Test whether group means differ, without assuming the groups have the same spread.

    This is Welch's ANOVA. Use it in place of :func:`one_way_anova` when the spreads differ.
    Effect size: eta squared, as for one-way ANOVA.
    """
    groups = _groups(df, group, value)
    eta2 = _eta_squared(groups, value)
    for name, values in groups.items():
        _need_spread(values, f"Group {name!r}")
    outcome = anova_oneway(list(groups.values()), use_var="unequal")
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"Mean {value} differs between at least two {group} groups",
        f"No evidence that mean {value} differs between {group} groups",
        _magnitude(eta2, ETA_CUTOFFS),
    )  # fmt: skip
    n = sum(len(values) for values in groups.values())
    return HypothesisResult("Welch's ANOVA", float(outcome.statistic), float(outcome.pvalue),
                            eta2, "eta squared", conclusion, alpha,
                            {"k": len(groups), "n": n})  # fmt: skip


def tukey_hsd(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05) -> pd.DataFrame:
    """Compare every pair of groups and return a table, with p-values adjusted for many tests."""
    groups = _groups(df, group, value)
    names = list(groups)
    if not any(np.ptp(values) > 0 for values in groups.values()):
        raise ValueError("Tukey's test needs spread within groups. Check the measurements.")
    outcome = stats.tukey_hsd(*groups.values())
    _check_p_values(outcome.pvalue, alpha)
    interval = outcome.confidence_interval(confidence_level=1 - alpha)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rows.append({
                "group_a": names[i], "group_b": names[j],
                "mean_diff": groups[names[i]].mean() - groups[names[j]].mean(),
                "ci_low": interval.low[i, j], "ci_high": interval.high[i, j],
                "p_adj": outcome.pvalue[i, j], "reject": outcome.pvalue[i, j] < alpha,
            })  # fmt: skip
    return pd.DataFrame(rows)


def _holm_pairs(groups: dict, *, ranks: bool, alpha: float) -> pd.DataFrame:
    """Use the same question for every pair, adjusting for all pairs together."""
    rows = []
    for a, b in combinations(groups, 2):
        x, y = groups[a], groups[b]
        if ranks:
            result = stats.mannwhitneyu(x, y, alternative="two-sided")
            effect = {"rank_biserial_r": 2 * result.statistic / (len(x) * len(y)) - 1}
        else:
            result = stats.ttest_ind(x, y, equal_var=False)
            effect = {"mean_diff": x.mean() - y.mean()}
        rows.append({"group_a": a, "group_b": b, **effect, "p_value": result.pvalue})
    table = pd.DataFrame(rows)
    _check_p_values(table["p_value"], alpha)
    table["p_adj"] = multipletests(table["p_value"], alpha=alpha, method="holm")[1]
    table["reject"] = table["p_adj"] < alpha
    return table


def kruskal_wallis(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Run the rank-based version of one-way ANOVA. Effect size: epsilon squared."""
    groups = _groups(df, group, value)
    outcome = stats.kruskal(*groups.values())
    n = sum(len(values) for values in groups.values())
    eps2 = outcome.statistic / ((n**2 - 1) / (n + 1))
    conclusion = _decide(
        outcome.pvalue, alpha,
        f"The distribution of {value} differs between at least two {group} groups",
        f"No evidence that {value} differs between {group} groups",
        _magnitude(eps2, ETA_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("Kruskal-Wallis", float(outcome.statistic), float(outcome.pvalue),
                            float(eps2), "epsilon squared", conclusion, alpha,
                            {"k": len(groups), "n": n})  # fmt: skip


# Assumption checks


def normality_by_group(
    df: pd.DataFrame, group: str | None, value: str, alpha: float = 0.05
) -> pd.DataFrame:
    """Return whether each group looks bell-shaped (normal), by the Shapiro-Wilk test.

    With ``group`` set to None, the whole column is checked. Large groups get flagged for
    tiny departures, so look at a histogram too. Groups over 5,000 rows are sampled down.
    A group with fewer than 3 rows or no spread has a missing ``looks_normal`` value.
    """
    if group is None:
        groups = {"all": _clean(df[value])}
    else:
        groups = _groups(df, group, value)
    rng = np.random.default_rng(settings.SEED)
    rows = []
    for name, values in groups.items():
        if len(values) > 5000:
            values = rng.choice(values, 5000, replace=False)
        can_test = len(values) >= 3 and np.ptp(values) > 0
        outcome = stats.shapiro(values) if can_test else None
        if outcome is not None:
            _check_p_values(outcome.pvalue, alpha)
        rows.append({
            "group": name, "n": len(values),
            "skew": float(stats.skew(values)) if can_test else np.nan,
            "shapiro_W": outcome.statistic if outcome else np.nan,
            "p_value": outcome.pvalue if outcome else np.nan,
            "looks_normal": bool(outcome.pvalue >= alpha) if outcome else pd.NA,
        })  # fmt: skip
    table = pd.DataFrame(rows).set_index("group")
    table["looks_normal"] = table["looks_normal"].astype("boolean")
    return table


def equal_variance(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Test whether groups have the same spread, using Levene's test around the median.

    Effect size: the largest group variance divided by the smallest.
    """
    groups = _groups(df, group, value)
    if len(groups) < 2 or any(len(values) < 2 for values in groups.values()):
        raise ValueError("Levene's test needs at least two groups with two or more values each.")
    # Levene divides by the variation in distances from each group's median.
    if all(np.ptp(np.abs(values - np.median(values))) == 0 for values in groups.values()):
        raise ValueError(
            "Levene's test is undefined because distances from the median never vary "
            "within a group. Check the measurements or collect more observations."
        )
    outcome = stats.levene(*groups.values(), center="median")
    _check_p_values(outcome.pvalue, alpha)
    variances = [values.var(ddof=1) for values in groups.values()]
    ratio = max(variances) / min(variances) if min(variances) > 0 else np.nan
    if outcome.pvalue < alpha:
        conclusion = (f"The groups differ in spread ({_fmt_p(outcome.pvalue)}). Welch's t-test "
                      "and Welch's ANOVA allow for this; plain ANOVA and Tukey pairs assume "
                      "equal spread.")  # fmt: skip
    else:
        conclusion = (f"Levene finds no clear difference in spread ({_fmt_p(outcome.pvalue)}). "
                      "That is not proof the spreads are equal.")  # fmt: skip
    return HypothesisResult("Levene (median)", float(outcome.statistic), float(outcome.pvalue),
                            float(ratio), "max/min variance ratio", conclusion, alpha)  # fmt: skip


# Choosing a test


def decision_table() -> pd.DataFrame:
    """Return a table of common questions, the test to use, and its rank-based fallback."""
    rows = [
        ("Is a mean equal to a reference value?", "1 numeric", "one-sample t",
         "Wilcoxon signed-rank vs the value", "Cohen's d"),
        ("Do two independent groups differ?", "numeric + 2-level group", "Welch two-sample t",
         "Mann-Whitney U", "Cohen's d / rank-biserial r"),
        ("Do paired measurements differ?", "2 numeric on the same units", "paired t",
         "Wilcoxon signed-rank", "d_z / rank-biserial r"),
        ("Do three or more groups differ?", "numeric + k-level group",
         "one-way ANOVA + Tukey HSD (Welch's ANOVA if spreads differ)", "Kruskal-Wallis",
         "eta squared / epsilon squared"),
        ("Do counts match expected shares?", "1 categorical", "chi-square goodness of fit",
         "exact multinomial test (small n)", "Cohen's w"),
        ("Are two categorical variables related?", "2 categorical", "chi-square independence",
         "Fisher's exact test (2x2, small n)", "Cramer's V"),
    ]  # fmt: skip
    return pd.DataFrame(
        rows, columns=["question", "data", "parametric test", "rank-based / exact alternative",
                       "effect size"],
    )  # fmt: skip


def compare_groups(
    df: pd.DataFrame, group: str, value: str, alpha: float = 0.05
) -> dict[str, object]:
    """Check the assumptions, run the right test across groups, and return both tests.

    A group counts as normal enough when it passes Shapiro-Wilk, or when it has at least
    30 rows and its skew is between -1 and 1. Large groups fail Shapiro-Wilk for tiny
    departures that do not matter.

    Two groups: Welch's t-test, or Mann-Whitney if any group is not normal enough.
    Three or more: one-way ANOVA when the groups are normal enough and Levene's test finds
    no difference in spread, Welch's ANOVA when they are normal enough but the spreads
    differ, and Kruskal-Wallis when any group is not normal enough. You get both a
    means-based and a rank-based test back, so you can see whether the choice changes the
    answer.

    ``posthoc`` compares pairs using Tukey after plain ANOVA. Otherwise it uses Welch
    or Mann-Whitney tests with Holm's correction across all pairs.
    """
    groups = _groups(df, group, value)
    if len(groups) < 2:
        raise ValueError(
            f"{group!r} has only {len(groups)} group(s) with data, so there is nothing to compare. "
            "Pass a column with at least two groups that have values."
        )
    normality = normality_by_group(df, group, value, alpha)
    variance = equal_variance(df, group, value, alpha)
    large_and_mild = (normality["n"] >= 30) & (normality["skew"].abs() < 1)
    # A group too small to test has no looks_normal value. Count it as not normal enough.
    normal = bool((normality["looks_normal"].fillna(False) | large_and_mild).all())
    results: dict[str, object] = {"normality": normality, "equal_variance": variance}
    if len(groups) == 2:
        (label_a, a), (label_b, b) = groups.items()
        labels = (str(label_a), str(label_b))
        parametric = two_sample_t(a, b, alpha=alpha, labels=labels)
        rank = mann_whitney(a, b, alpha=alpha, labels=labels)
        results["chosen"] = parametric if normal else rank
        results["alternative"] = rank if normal else parametric
    else:
        rank = kruskal_wallis(df, group, value, alpha)
        # Welch's ANOVA needs every group to vary. Without that, fall back to ranks.
        every_group_varies = all(len(v) > 1 and np.ptp(v) > 0 for v in groups.values())
        use_welch = normal and variance.significant and every_group_varies
        if use_welch:
            parametric = welch_anova(df, group, value, alpha)
        else:
            parametric = one_way_anova(df, group, value, alpha)
        use_parametric = use_welch or (normal and not variance.significant)
        results["chosen"] = parametric if use_parametric else rank
        results["alternative"] = rank if use_parametric else parametric
        if results["chosen"].test == "one-way ANOVA":
            results["posthoc"] = tukey_hsd(df, group, value, alpha)
        else:
            ranks = results["chosen"] is rank
            results["posthoc"] = _holm_pairs(groups, ranks=ranks, alpha=alpha)
            explanation = (
                "Mann-Whitney compares ranks. Positive rank_biserial_r favors higher values in A."
                if ranks
                else "Welch compares means. mean_diff is A minus B."
            )
            results["posthoc_note"] = (
                f"The chosen test is {results['chosen'].test}. Tukey assumes bell-shaped groups "
                f"with equal spread. {explanation} Read p_adj for the Holm correction across pairs."
            )
    return results
