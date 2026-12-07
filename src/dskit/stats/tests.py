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
* one-way ANOVA: eta squared; Kruskal-Wallis: epsilon squared.

The size labels (negligible, small, medium, large) are rough conventions with fixed
cut-offs. Two effect sizes on the same data can get different labels.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd
from scipy import stats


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
    return pd.DataFrame([r.to_series() for r in results]).set_index("test")


# Helpers


def _fmt_p(p: float) -> str:
    """Return the p-value as text, such as ``p < 0.001`` or ``p = 0.042``."""
    return "p < 0.001" if p < 0.001 else f"p = {p:.3f}"


def _num(value: float) -> str:
    """Return a number as text: commas for big values, 3 significant digits otherwise."""
    return f"{value:,.0f}" if abs(value) >= 1000 else f"{value:.3g}"


def _clean(x) -> np.ndarray:
    """Return ``x`` as a float array with missing values dropped."""
    x = np.asarray(x, dtype=float)
    return x[~np.isnan(x)]


def _magnitude(value: float, cutoffs: tuple[float, float, float]) -> str:
    """Return the size label of an effect: negligible, small, medium, or large."""
    v = abs(value)
    small, medium, large = cutoffs
    if v < small:
        return "negligible"
    if v < medium:
        return "small"
    if v < large:
        return "medium"
    return "large"


# The usual rule-of-thumb cut-offs for small, medium, and large effects
# (from Jacob Cohen).
D_CUTOFFS = (0.2, 0.5, 0.8)
R_CUTOFFS = (0.1, 0.3, 0.5)
ETA_CUTOFFS = (0.01, 0.06, 0.14)


def _decide(p: float, alpha: float, if_sig: str, if_not: str, size: str) -> str:
    """Return the conclusion sentence, with the p-value, the cut-off, and the effect size."""
    if p < alpha:
        return f"{if_sig} ({_fmt_p(p)}, below the {alpha} cut-off). The effect is {size}."
    return f"{if_not} ({_fmt_p(p)}, not below the {alpha} cut-off). The effect seen is {size}."


# t-tests: compare means


def one_sample_t(
    x, popmean: float, alpha: float = 0.05, alternative: str = "two-sided", name: str = "mean"
) -> HypothesisResult:
    """Test whether the mean of ``x`` differs from ``popmean``. Effect size: Cohen's d."""
    x = _clean(x)
    res = stats.ttest_1samp(x, popmean, alternative=alternative)
    d = (x.mean() - popmean) / x.std(ddof=1)
    direction = "above" if x.mean() > popmean else "below"
    conclusion = _decide(
        res.pvalue, alpha,
        f"The {name} ({_num(x.mean())}) is {direction} {popmean:g}",
        f"No evidence that the {name} ({_num(x.mean())}) differs from {popmean:g}",
        _magnitude(d, D_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("one-sample t", float(res.statistic), float(res.pvalue), float(d),
                            "Cohen's d", conclusion, alpha,
                            {"n": len(x), "mean": x.mean(), "df": len(x) - 1})  # fmt: skip


def cohens_d(a, b) -> float:
    """Return the gap between two means, in standard deviations (the typical spread)."""
    a, b = _clean(a), _clean(b)
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.var(ddof=1) + (nb - 1) * b.var(ddof=1)) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled)


def two_sample_t(
    a, b, equal_var: bool = False, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("group A", "group B"),
) -> HypothesisResult:  # fmt: skip
    """Test whether two separate groups have different means.

    Uses Welch's t-test, which does not assume equal spread, unless ``equal_var`` is True.
    """
    a, b = _clean(a), _clean(b)
    res = stats.ttest_ind(a, b, equal_var=equal_var, alternative=alternative)
    d = cohens_d(a, b)
    higher, lower = labels if a.mean() > b.mean() else labels[::-1]
    conclusion = _decide(
        res.pvalue, alpha,
        f"{higher} has a higher mean than {lower} ({_num(a.mean())} vs {_num(b.mean())})",
        f"No evidence of a difference in means between {labels[0]} and {labels[1]} "
        f"({_num(a.mean())} vs {_num(b.mean())})",
        _magnitude(d, D_CUTOFFS),
    )  # fmt: skip
    test = "Student two-sample t" if equal_var else "Welch two-sample t"
    return HypothesisResult(test, float(res.statistic), float(res.pvalue), d, "Cohen's d",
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
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    keep = ~(np.isnan(before) | np.isnan(after))
    before, after = before[keep], after[keep]
    res = stats.ttest_rel(before, after, alternative=alternative)
    diff = before - after
    dz = diff.mean() / diff.std(ddof=1)
    conclusion = _decide(
        res.pvalue, alpha,
        f"On average {labels[0]} differs from {labels[1]} by {_num(diff.mean())}",
        f"No evidence that {labels[0]} and {labels[1]} differ on average "
        f"(mean difference {_num(diff.mean())})",
        _magnitude(dz, D_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("paired t", float(res.statistic), float(res.pvalue), float(dz),
                            "d_z", conclusion, alpha,
                            {"n_pairs": len(diff), "mean_difference": diff.mean()})  # fmt: skip


# Rank-based tests: they replace each value by its place in sorted order (its rank).
# That compares order, not means, so outliers and lopsided data matter less.


def mann_whitney(
    a, b, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("group A", "group B"),
) -> HypothesisResult:  # fmt: skip
    """Run the rank-based version of the two-sample t-test. Effect size: rank-biserial r."""
    a, b = _clean(a), _clean(b)
    res = stats.mannwhitneyu(a, b, alternative=alternative)
    r = 2 * res.statistic / (len(a) * len(b)) - 1  # P(a > b) - P(a < b)
    higher, lower = labels if r > 0 else labels[::-1]
    conclusion = _decide(
        res.pvalue, alpha,
        f"Values in {higher} tend to be larger than in {lower} "
        f"(medians {_num(np.median(a))} vs {_num(np.median(b))})",
        f"No evidence that values in {labels[0]} and {labels[1]} differ "
        f"(medians {_num(np.median(a))} vs {_num(np.median(b))})",
        _magnitude(r, R_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("Mann-Whitney U", float(res.statistic), float(res.pvalue), float(r),
                            "rank-biserial r", conclusion, alpha)  # fmt: skip


def wilcoxon_signed_rank(
    before, after, alpha: float = 0.05, alternative: str = "two-sided",
    labels: tuple[str, str] = ("first", "second"),
) -> HypothesisResult:  # fmt: skip
    """Run the rank-based version of the paired t-test. Effect size: rank-biserial r."""
    before, after = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    diff = before - after
    diff = diff[~np.isnan(diff) & (diff != 0)]
    res = stats.wilcoxon(diff, alternative=alternative)
    ranks = stats.rankdata(np.abs(diff))
    r = (ranks[diff > 0].sum() - ranks[diff < 0].sum()) / ranks.sum()
    conclusion = _decide(
        res.pvalue, alpha,
        f"{labels[0]} tends to be {'larger' if r > 0 else 'smaller'} than {labels[1]} "
        f"(median difference {_num(np.median(diff))})",
        f"No evidence of a systematic difference between {labels[0]} and {labels[1]}",
        _magnitude(r, R_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("Wilcoxon signed-rank", float(res.statistic), float(res.pvalue),
                            float(r), "rank-biserial r", conclusion, alpha,
                            {"n_nonzero_pairs": len(diff)})  # fmt: skip


# Chi-square tests: compare counts in categories


def chi_square_gof(observed, expected_proportions=None, alpha: float = 0.05) -> HypothesisResult:
    """Test whether category counts match the shares you expect.

    With no ``expected_proportions``, every category is expected to be equally common.
    ``observed`` can be a Series of counts (index = categories) or raw category values.
    Effect size: Cohen's w.
    """
    counts = observed if _is_counts(observed) else pd.Series(observed).value_counts().sort_index()
    counts = pd.Series(counts, dtype=float)
    n = counts.sum()
    if expected_proportions is None:
        probs = np.full(len(counts), 1 / len(counts))
    else:
        probs = pd.Series(expected_proportions, dtype=float).reindex(counts.index).to_numpy()
        probs = probs / probs.sum()
    expected = probs * n
    res = stats.chisquare(counts.to_numpy(), expected)
    w = np.sqrt(res.statistic / n)
    conclusion = _decide(
        res.pvalue, alpha,
        "The category counts do not follow the expected proportions",
        "The category counts are consistent with the expected proportions",
        _magnitude(w, R_CUTOFFS),
    )  # fmt: skip
    table = pd.DataFrame({"observed": counts, "expected": expected})
    return HypothesisResult("chi-square goodness of fit", float(res.statistic),
                            float(res.pvalue), float(w), "Cohen's w", conclusion, alpha,
                            {"table": table, "df": len(counts) - 1})  # fmt: skip


def _is_counts(obj) -> bool:
    """Return True when ``obj`` is already a Series of counts, one per category."""
    return isinstance(obj, pd.Series) and pd.api.types.is_numeric_dtype(obj) and obj.index.is_unique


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
    """
    table = pd.crosstab(df[row], df[col])
    res = stats.chi2_contingency(table, correction=False)
    v = cramers_v(table)
    small_cells = float((res.expected_freq < 5).mean())
    conclusion = _decide(
        res.pvalue, alpha,
        f"{row} and {col} are associated",
        f"No evidence of an association between {row} and {col}",
        _magnitude(v, R_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("chi-square independence", float(res.statistic), float(res.pvalue),
                            v, "Cramer's V", conclusion, alpha,
                            {"table": table, "dof": int(res.dof),
                             "share_expected_below_5": small_cells})  # fmt: skip


# Three or more groups


def _groups(df: pd.DataFrame, group: str, value: str) -> dict:
    """Return the ``value`` array of each group, with missing rows dropped."""
    data = df[[group, value]].dropna()
    return {k: v[value].to_numpy(dtype=float) for k, v in data.groupby(group, observed=True)}


def one_way_anova(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Test whether group means differ (analysis of variance, ANOVA).

    Effect size: eta squared, the share of the spread in ``value`` that the groups explain.
    """
    groups = _groups(df, group, value)
    res = stats.f_oneway(*groups.values())
    allv = np.concatenate(list(groups.values()))
    ss_between = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups.values())
    eta2 = ss_between / ((allv - allv.mean()) ** 2).sum()
    conclusion = _decide(
        res.pvalue, alpha,
        f"Mean {value} differs between at least two {group} groups",
        f"No evidence that mean {value} differs between {group} groups",
        _magnitude(eta2, ETA_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("one-way ANOVA", float(res.statistic), float(res.pvalue),
                            float(eta2), "eta squared", conclusion, alpha,
                            {"k": len(groups), "n": len(allv)})  # fmt: skip


def tukey_hsd(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05) -> pd.DataFrame:
    """Compare every pair of groups and return a table, with p-values adjusted for many tests."""
    groups = _groups(df, group, value)
    names = list(groups)
    res = stats.tukey_hsd(*groups.values())
    ci = res.confidence_interval(confidence_level=1 - alpha)
    rows = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            rows.append({
                "group_a": names[i], "group_b": names[j],
                "mean_diff": groups[names[i]].mean() - groups[names[j]].mean(),
                "ci_low": ci.low[i, j], "ci_high": ci.high[i, j],
                "p_adj": res.pvalue[i, j], "reject": res.pvalue[i, j] < alpha,
            })  # fmt: skip
    return pd.DataFrame(rows)


def kruskal_wallis(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Run the rank-based version of one-way ANOVA. Effect size: epsilon squared."""
    groups = _groups(df, group, value)
    res = stats.kruskal(*groups.values())
    n = sum(len(g) for g in groups.values())
    eps2 = res.statistic / ((n**2 - 1) / (n + 1))
    conclusion = _decide(
        res.pvalue, alpha,
        f"The distribution of {value} differs between at least two {group} groups",
        f"No evidence that {value} differs between {group} groups",
        _magnitude(eps2, ETA_CUTOFFS),
    )  # fmt: skip
    return HypothesisResult("Kruskal-Wallis", float(res.statistic), float(res.pvalue),
                            float(eps2), "epsilon squared", conclusion, alpha,
                            {"k": len(groups), "n": n})  # fmt: skip


# Assumption checks


def normality_by_group(
    df: pd.DataFrame, group: str | None, value: str, alpha: float = 0.05
) -> pd.DataFrame:
    """Return whether each group looks bell-shaped (normal), by the Shapiro-Wilk test.

    With ``group`` set to None, the whole column is checked. Large groups get flagged for
    tiny departures, so look at a histogram too. Groups over 5,000 rows are sampled down.
    """
    if group is None:
        groups = {"all": _clean(df[value])}
    else:
        groups = _groups(df, group, value)
    rng = np.random.default_rng(42)
    rows = []
    for name, x in groups.items():
        if len(x) > 5000:
            x = rng.choice(x, 5000, replace=False)
        res = stats.shapiro(x) if len(x) >= 3 else None
        rows.append({
            "group": name, "n": len(x),
            "skew": float(stats.skew(x)) if len(x) > 2 else np.nan,
            "shapiro_W": res.statistic if res else np.nan,
            "p_value": res.pvalue if res else np.nan,
            "looks_normal": bool(res.pvalue >= alpha) if res else False,
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("group")


def equal_variance(df: pd.DataFrame, group: str, value: str, alpha: float = 0.05):
    """Test whether groups have the same spread, using Levene's test around the median.

    Effect size: the largest group variance divided by the smallest.
    """
    groups = _groups(df, group, value)
    res = stats.levene(*groups.values(), center="median")
    variances = [g.var(ddof=1) for g in groups.values()]
    ratio = max(variances) / min(variances)
    if res.pvalue < alpha:
        conclusion = (f"The groups differ in spread ({_fmt_p(res.pvalue)}). Welch's t-test "
                      "allows for this; ANOVA and Tukey pairs assume equal spread.")  # fmt: skip
    else:
        conclusion = (f"Levene finds no clear difference in spread ({_fmt_p(res.pvalue)}). "
                      "That is not proof the spreads are equal.")  # fmt: skip
    return HypothesisResult("Levene (median)", float(res.statistic), float(res.pvalue),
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
         "one-way ANOVA + Tukey HSD", "Kruskal-Wallis", "eta squared / epsilon squared"),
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
    Three or more: one-way ANOVA plus Tukey pairs, or Kruskal-Wallis if any group is not
    normal enough or the spreads differ. Kruskal-Wallis does not fix unequal spread
    (Welch's ANOVA does), so read the Tukey pairs with care then. You get both tests
    back, so you can see whether the choice changes the answer.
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
    normal = bool((normality["looks_normal"] | large_and_mild).all())
    out: dict[str, object] = {"normality": normality, "equal_variance": variance}
    if len(groups) == 2:
        (la, a), (lb, b) = groups.items()
        labels = (str(la), str(lb))
        parametric = two_sample_t(a, b, alpha=alpha, labels=labels)
        rank = mann_whitney(a, b, alpha=alpha, labels=labels)
        out["chosen"] = parametric if normal else rank
        out["alternative"] = rank if normal else parametric
    else:
        parametric = one_way_anova(df, group, value, alpha)
        rank = kruskal_wallis(df, group, value, alpha)
        use_parametric = normal and not variance.significant
        out["chosen"] = parametric if use_parametric else rank
        out["alternative"] = rank if use_parametric else parametric
        out["posthoc"] = tukey_hsd(df, group, value, alpha)
    return out
