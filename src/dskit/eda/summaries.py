"""Summary tables for a first look at a dataset."""

from __future__ import annotations

import numpy as np
import pandas as pd


def column_profile(df: pd.DataFrame) -> pd.DataFrame:
    """Count recorded, missing, and distinct values without printing any records."""
    if not isinstance(df, pd.DataFrame) or df.empty:
        raise ValueError("No rows or columns to summarize. Check that the file holds one table.")
    if not df.columns.is_unique:
        raise ValueError("Column names repeat. Give each column a different name first.")
    return pd.DataFrame(
        {
            "type": df.dtypes.astype(str),
            "present": df.count(),
            "missing": df.isna().sum(),
            "distinct present": df.nunique(),
        }
    ).sort_values("missing", ascending=False, kind="stable")


def _columns(df: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    if not isinstance(names, list) or not names or len(set(names)) != len(names):
        raise ValueError("Give a nonempty list of column names. List each column once.")
    missing = [name for name in names if name not in df]
    if missing:
        raise ValueError(f"Columns {missing} are missing. Check the names in the first table.")
    return df[names]


def key_counts(df: pd.DataFrame, keys: list[str]) -> dict[str, int]:
    """Count incomplete keys separately so two missing IDs never count as a match."""
    values = _columns(df, keys)
    complete = values.dropna()
    return {
        "rows with incomplete keys": len(values) - len(complete),
        "distinct complete keys": len(complete.drop_duplicates()),
        "rows sharing a complete key": int(complete.duplicated(keep=False).sum()),
    }


def measure_summary(df: pd.DataFrame, measures: list[str]) -> pd.DataFrame:
    """Summarize only the requested measurements, with a count beside each range."""
    values = _columns(df, measures)
    if len(values.select_dtypes("number").columns) != len(measures):
        raise ValueError("MEASURES needs number columns. Check the types in the first table.")
    if np.isinf(values.to_numpy(dtype=float, na_value=np.nan)).any():
        raise ValueError(
            "A measurement is infinite. Check the units and source before summarizing."
        )
    return values.agg(["count", "min", "median", "max"]).T


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Return a summary of each number column, plus skew, kurtosis, and missing count.

    Skew says how lopsided the values are. Kurtosis says how heavy the extreme tails are.
    """
    numeric = df.select_dtypes("number")
    table = numeric.describe().T
    table["skew"] = numeric.skew()
    table["kurtosis"] = numeric.kurt()
    table["missing"] = numeric.isna().sum()
    return table


def value_counts_table(df: pd.DataFrame, columns: list[str], top: int = 10) -> pd.DataFrame:
    """Return the most common values of each column, with count and share."""
    rows = []
    for column in columns:
        counts = df[column].value_counts(dropna=False)
        for value, count in counts.head(top).items():
            rows.append(
                {"column": column, "value": value, "count": count, "share": count / len(df)}
            )
    return pd.DataFrame(rows)


def missing_table(df: pd.DataFrame) -> pd.DataFrame:
    """Return the missing count and share for each column with gaps, most missing first."""
    missing = df.isna().sum()
    table = pd.DataFrame({"missing": missing, "share": missing / len(df)})
    return table[table["missing"] > 0].sort_values("missing", ascending=False)


def data_quality(df: pd.DataFrame) -> dict:
    """Return key counts in one row, so you can compare a table before and after cleaning."""

    return {
        "rows": len(df),
        "columns": df.shape[1],
        "duplicate rows": int(df.duplicated().sum()),
        "missing cells": int(df.isna().sum().sum()),
        "missing share": float(df.isna().mean().mean()) if df.size else 0.0,
    }
