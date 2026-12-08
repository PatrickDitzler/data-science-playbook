from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dskit.data import synthetic
from dskit.wrangle import aggregation as agg


@pytest.fixture
def payroll():
    return synthetic.make("nyc_payroll", n=300)


def test_apply_dtypes(payroll):
    typed = agg.apply_dtypes(
        payroll, {"fiscal_year": "int64", "base_salary": "float32", "nope": "str"}
    )
    assert typed["base_salary"].dtype == np.float32
    assert "nope" not in typed.columns


def test_normalize_text_columns(payroll):
    tidied = agg.normalize_text_columns(payroll)
    assert "Manhattan  " in set(payroll["work_location_borough"])
    assert "Manhattan  " not in set(tidied["work_location_borough"])
    assert set(tidied["work_location_borough"]) <= {
        "MANHATTAN",
        "BROOKLYN",
        "QUEENS",
        "BRONX",
        "RICHMOND",
    }
    assert tidied["base_salary"].equals(payroll["base_salary"])

    only = agg.normalize_text_columns(payroll, ["pay_basis"])
    assert set(only["pay_basis"]) <= {"PER ANNUM", "PER HOUR", "PER DAY"}
    assert only["work_location_borough"].equals(payroll["work_location_borough"])


def test_top_n_overall_and_by_group(payroll):
    top3 = agg.top_n(payroll, "total_ot_paid", n=3)
    assert len(top3) == 3
    assert top3["total_ot_paid"].tolist() == sorted(
        payroll["total_ot_paid"].nlargest(3), reverse=True
    )

    by_year = agg.top_n(payroll, "base_salary", n=2, by="fiscal_year")
    expected = payroll.groupby("fiscal_year")["base_salary"].nlargest(2)
    assert np.allclose(by_year["base_salary"].to_numpy(), expected.to_numpy())


def test_top_n_drops_zeros():
    df = pd.DataFrame({"g": ["a", "a", "b"], "v": [0.0, -1.0, 0.0]})  # g: group, v: value
    assert agg.top_n(df, "v", n=5)["v"].tolist() == [-1.0]
    assert len(agg.top_n(df, "v", n=5, drop_zero=False)) == 3


def test_top_groups(payroll):
    top = agg.top_groups(payroll, "agency_name", "ot_hours", n=3)
    expected = payroll.groupby("agency_name")["ot_hours"].sum().nlargest(3)
    assert top.index.tolist() == expected.index.tolist()
    assert np.allclose(top, expected)


def test_percent_of_total(payroll):
    percents = agg.percent_of_total(payroll["pay_basis"])
    assert percents.sum() == pytest.approx(100)
    assert np.allclose(percents, payroll["pay_basis"].value_counts(normalize=True) * 100)


def test_pivot_with_totals(payroll):
    pivot = agg.pivot_with_totals(payroll, "base_salary", "agency_name", "pay_basis", aggfunc="sum")
    assert "All" in pivot.index and "All" in pivot.columns
    assert pivot.loc["All", "All"] == pytest.approx(payroll["base_salary"].sum())
