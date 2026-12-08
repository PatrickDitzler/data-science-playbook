"""Group, pivot, and rank large tables.

Small helpers around pandas ``groupby`` and ``pivot_table``. ``top_n`` sorts first and
then takes the head of each group. That is faster than ``groupby().apply(top)`` and
avoids a pandas deprecation warning.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd


def apply_dtypes(df: pd.DataFrame, dtypes: Mapping[str, str]) -> pd.DataFrame:
    """Return ``df`` with each column's data type set from ``dtypes``, skipping absent columns."""
    return df.astype({column: dtype for column, dtype in dtypes.items() if column in df.columns})


def normalise_text_columns(df: pd.DataFrame, columns: Sequence[str] | None = None):
    """Return a copy with text columns upper-cased and trimmed (all, or only ``columns``).

    This turns ``"Manhattan  "`` and ``"MANHATTAN"`` into one group.
    """
    df = df.copy()
    for column in columns if columns is not None else df.columns:
        if pd.api.types.is_string_dtype(df[column]):
            df[column] = df[column].str.upper().str.strip()
    return df


def top_n(
    df: pd.DataFrame,
    column: str,
    n: int = 1,
    by: str | Sequence[str] | None = None,
    drop_zero: bool = True,
) -> pd.DataFrame:
    """Return the ``n`` rows with the largest ``column``, overall or within each ``by`` group.

    Zeros are left out by default, because a zero salary means "not paid", not a low rank.
    """
    ranked = df[df[column] != 0] if drop_zero else df
    ranked = ranked.sort_values(by=column, ascending=False)
    if by is None:
        return ranked.head(n)
    return (
        ranked.groupby(by, sort=True)
        .head(n)
        .sort_values(by=[by] if isinstance(by, str) else list(by), kind="stable")
    )


def top_groups(
    df: pd.DataFrame, by: str | Sequence[str], value: str, agg: str = "sum", n: int = 10
) -> pd.Series:
    """Return the ``n`` largest group totals of ``value`` (``agg`` picks how to total)."""
    return df.groupby(by)[value].agg(agg).sort_values(ascending=False).head(n)


def percent_of_total(series: pd.Series) -> pd.Series:
    """Return each category's share of a column, in percent. Missing values are left out."""
    counts = series.value_counts()
    return counts / counts.sum() * 100


def pivot_with_totals(
    df: pd.DataFrame,
    values: str,
    index: str,
    columns: str,
    aggfunc: str = "median",
    fill_value=None,
) -> pd.DataFrame:
    """Return a pivot table with an ``All`` row and column computed over all rows.

    The ``All`` cells use ``aggfunc`` too, so with a median they are medians, not sums.
    Empty cells stay blank. Filling them with 0 would show a median of 0 that no row has.
    """

    return pd.pivot_table(
        df,
        values=values,
        index=index,
        columns=columns,
        aggfunc=aggfunc,
        fill_value=fill_value,
        margins=True,
    )
