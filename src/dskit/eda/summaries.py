"""Summary tables for a first look at a dataset."""

from __future__ import annotations

import pandas as pd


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
