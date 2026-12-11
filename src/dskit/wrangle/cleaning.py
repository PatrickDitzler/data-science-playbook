"""Small cleaning steps for messy survey tables.

Each function does one thing and returns a new object, so your cleaning reads as a
list of steps. Three groups:

* typed-in survey answers: ``clean_column_names``, ``dedupe_by_keys``,
  ``consolidate_categories``, ``coerce_numeric``, ``bin_with_unknown``;
* coded survey answers, where a codebook says what each number means: ``recode``,
  ``recode_with_codebook``, ``codebook_report``;
* outlier fences for any number column: ``outlier_bounds``, ``compare_outlier_rules``,
  ``choose_outlier_rule``.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

# Typed-in answers


def clean_column_names(
    df: pd.DataFrame, replacements: Mapping[str, str] | None = None
) -> pd.DataFrame:
    """Return ``df`` with spaces trimmed from column names and garbled characters fixed.

    ``replacements`` maps a wrong character to the right one, for example a curly
    apostrophe that was read with the wrong text encoding.
    """
    columns = df.columns.str.strip()
    for wrong, right in (replacements or {}).items():
        columns = columns.str.replace(wrong, right, regex=False)
    return df.set_axis(columns, axis=1)


def dedupe_by_keys(df: pd.DataFrame, keys: str | list[str], keep: str = "first") -> pd.DataFrame:
    """Return ``df`` without rows that repeat the ID ``keys``, even if other columns differ.

    A row with a missing key is always kept: two blank IDs are two unknown people, not
    one person twice.
    """
    keys = [keys] if isinstance(keys, str) else list(keys)
    no_key = df[keys].isna().any(axis=1)
    return df[no_key | ~df.duplicated(subset=keys, keep=keep)]


def consolidate_categories(
    series: pd.Series,
    groups: Mapping[str, Iterable[str]],
    *,
    other: str | None = "Other",
    missing: str | None = None,
    strip: bool = True,
) -> pd.Series:
    """Return ``series`` with many spellings of the same answer mapped to one label per group.

    Matching ignores case, and outer spaces when ``strip`` is on. So ``"USA "``,
    ``"usa"`` and ``"Usa"`` all match ``"USA"``. Values in no group become ``other``.
    Set ``other=None`` to keep them as they are. Missing values become ``missing``,
    or stay missing when it is ``None``.
    """

    def normalize(value: str) -> str:
        value = str(value).lower()
        return value.strip() if strip else value

    lookup = {}
    for label, spellings in groups.items():
        lookup[normalize(label)] = label
        for spelling in spellings:
            lookup[normalize(spelling)] = label

    def convert(value):
        if pd.isna(value):
            return missing if missing is not None else value
        found = lookup.get(normalize(value))
        if found is not None:
            return found
        return other if other is not None else value

    return series.map(convert)


def coerce_numeric(
    series: pd.Series, lower: float | None = None, upper: float | None = None
) -> pd.Series:
    """Return typed-in numbers as real numbers. Anything unreadable or out of range is NaN."""
    values = pd.to_numeric(series, errors="coerce").astype("float64")
    if lower is not None:
        values = values.where(values >= lower)
    if upper is not None:
        values = values.where(values <= upper)
    return values


def bin_with_unknown(
    series: pd.Series,
    bins: list[float],
    labels: list[str],
    unknown: str = "unknown",
    unknown_first: bool = False,
) -> pd.Series:
    """Return numbers sorted into labeled ranges, with an ``unknown`` group for missing values.

    ``unknown`` comes last unless ``unknown_first=True``. Keeping it as a group means
    counts never quietly drop the rows that had no usable value. A value equal to the
    lowest edge belongs to the first range.
    """
    binned = pd.cut(series, bins=bins, labels=labels, include_lowest=True)
    binned = binned.cat.add_categories(unknown)
    order = [unknown, *labels] if unknown_first else [*labels, unknown]
    binned = binned.cat.reorder_categories(order)
    return binned.fillna(unknown)


# Coded answers


@dataclass(frozen=True)
class CodeRange:
    """Codes from ``low`` to ``high``, both included, changed by ``convert``."""

    low: float
    high: float
    convert: Callable[[pd.Series], pd.Series] = lambda codes: codes


def _spec(spec) -> dict:
    spec = dict(spec)
    spec.setdefault("map", {})
    spec.setdefault("ranges", [])
    spec.setdefault("missing", [])
    spec["ranges"] = [
        rule if isinstance(rule, CodeRange) else CodeRange(*rule) for rule in spec["ranges"]
    ]
    return spec


def recode(series: pd.Series, spec: Mapping) -> pd.Series:
    """Return one coded survey column as real values, using its codebook entry.

    ``spec`` keys (all optional):

    * ``map``: exact code -> value (``{555: 0}``, ``{1: "Yes"}``);
    * ``ranges``: ``CodeRange(low, high, convert)`` or ``(low, high, convert)`` tuples.
      ``convert`` gets the codes in that range as a Series and returns a Series or an array;
    * ``missing``: codes meaning "don't know" or "refused". They become NaN;
    * ``categories`` and ``ordered``: return categories in this order.

    Codes that match no rule are unexpected and become NaN.
    """
    spec = _spec(spec)
    recoded = pd.Series(np.nan, index=series.index, dtype="object")
    for code_range in spec["ranges"]:
        mask = series.between(code_range.low, code_range.high)
        if mask.any():
            recoded[mask] = np.asarray(code_range.convert(series[mask]))
    for code, value in spec["map"].items():
        recoded[series == code] = value
    recoded[series.isin(spec["missing"])] = np.nan
    if "categories" in spec:
        return pd.Series(
            pd.Categorical(
                recoded, categories=spec["categories"], ordered=spec.get("ordered", False)
            ),
            index=series.index,
            name=series.name,
        )
    converted = pd.to_numeric(recoded, errors="coerce").astype("float64")
    if converted.notna().sum() == recoded.notna().sum():  # every recoded value is a number
        return converted.rename(series.name)
    return recoded.rename(series.name)


def recode_with_codebook(
    df: pd.DataFrame, codebook: Mapping[str, Mapping], dropna: bool = True
) -> pd.DataFrame:
    """Return the codebook's columns, each recoded, with incomplete rows dropped.

    With ``dropna`` on, a row is dropped if any column is blank, "don't know",
    "refused", or an unexpected code.
    """
    recoded = pd.DataFrame({column: recode(df[column], spec) for column, spec in codebook.items()})
    return recoded.dropna() if dropna else recoded


def codebook_report(df: pd.DataFrame, codebook: Mapping[str, Mapping]) -> pd.DataFrame:
    """Return a count, per column, of answers that are valid, "don't know", blank, or unexpected."""
    rows = {}
    for column, spec in codebook.items():
        spec = _spec(spec)
        raw = df[column]
        blank = raw.isna()
        missing_code = raw.isin(spec["missing"])
        valid = recode(raw, spec).notna()
        rows[column] = {
            "valid": int(valid.sum()),
            "don't know / refused": int(missing_code.sum()),
            "blank": int(blank.sum()),
            "unexpected": int((~valid & ~blank & ~missing_code).sum()),
        }
    table = pd.DataFrame(rows).T
    table["valid share"] = table["valid"] / len(df)
    return table


# Outliers: values far from the rest


def outlier_bounds(series: pd.Series, method: str = "iqr", k: float | None = None):
    """Return the lower and upper outlier cut-offs for one number column.

    * ``"iqr"``: Q1 - k * IQR to Q3 + k * IQR (``k`` defaults to 1.5). IQR is the
      width of the middle half of the data;
    * ``"3sd"``: mean - k * SD to mean + k * SD (``k`` defaults to 3). SD is the
      standard deviation, the typical distance from the mean.
    """
    values = series.dropna()
    if method == "iqr":
        k = 1.5 if k is None else k
        q1, q3 = values.quantile([0.25, 0.75])
        return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))
    if method == "3sd":
        k = 3.0 if k is None else k
        mean, std = values.mean(), values.std()
        return float(mean - k * std), float(mean + k * std)
    raise ValueError(
        f"Unknown outlier method {method!r}: only two rules are built in. Use 'iqr' or '3sd'."
    )


def compare_outlier_rules(series: pd.Series) -> pd.DataFrame:
    """Return, for each rule, the cut-offs, the rows removed, and how lopsided (skewed) the rest is."""
    values = series.dropna()
    rows = {"none": {"lower": values.min(), "upper": values.max(), "removed": 0,
                     "skew after": values.skew()}}  # fmt: skip
    for method in ("3sd", "iqr"):
        lower, upper = outlier_bounds(values, method)
        kept = values[values.between(lower, upper)]
        rows[method] = {
            "lower": lower,
            "upper": upper,
            "removed": int(len(values) - len(kept)),
            "skew after": kept.skew(),
        }
    return pd.DataFrame(rows).T


def choose_outlier_rule(series: pd.Series, skew_limit: float = 0.5) -> str:
    """Return ``"3sd"`` or ``"iqr"``, picked from the shape of the data.

    A rough rule of thumb, not a test. The 3-SD rule assumes the data is roughly
    symmetric, so try it first. If what is left is still skewed beyond +/- ``skew_limit``,
    use the IQR rule, which is based on quartiles. Removing tail values lowers skew by
    itself, so always check who the chosen fence removes.
    """

    table = compare_outlier_rules(series)
    return "3sd" if abs(table.loc["3sd", "skew after"]) <= skew_limit else "iqr"
