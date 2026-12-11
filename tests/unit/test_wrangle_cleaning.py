from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dskit.data import synthetic
from dskit.wrangle import cleaning


@pytest.fixture
def candy():
    return synthetic.make("candy_2017", n=200)


@pytest.fixture
def brfss():
    return synthetic.make("brfss_2021", n=200)


# Typed-in answers


def test_clean_column_names_strips_and_replaces():
    df = pd.DataFrame(columns=[" Q6 | HersheyÕs ", "Q1"])
    out = cleaning.clean_column_names(df, {"Õ": "'"})
    assert list(out.columns) == ["Q6 | Hershey's", "Q1"]
    assert df.columns[0] == " Q6 | HersheyÕs "  # input untouched


def test_dedupe_by_keys_removes_repeated_ids(candy):
    assert candy["Internal ID"].duplicated().sum() > 0  # the factory adds repeats
    out = cleaning.dedupe_by_keys(candy, "Internal ID")
    assert out["Internal ID"].is_unique
    assert len(out) == candy["Internal ID"].nunique()
    both = cleaning.dedupe_by_keys(candy, ["Internal ID", "Q2: GENDER"])
    assert len(both) >= len(out)


def test_dedupe_by_keys_keeps_rows_with_a_missing_key():
    df = pd.DataFrame({"id": [1, 1, np.nan, np.nan, 2], "answer": list("abcde")})
    out = cleaning.dedupe_by_keys(df, "id")
    assert out["answer"].tolist() == ["a", "c", "d", "e"]


def test_bin_with_unknown_puts_the_lowest_edge_in_the_first_range():
    out = cleaning.bin_with_unknown(pd.Series([0, 5, 10, np.nan]), [0, 10, 20], ["low", "high"])
    assert out.tolist() == ["low", "low", "low", "unknown"]


def test_recode_accepts_a_convert_that_returns_an_array():
    spec = {"ranges": [(1, 3, lambda codes: codes.to_numpy() * 10)]}
    assert cleaning.recode(pd.Series([1, 2, 9]), spec).tolist()[:2] == [10.0, 20.0]


def test_consolidate_categories(candy):
    groups = {"USA": {"usa", "united states", "us", "murica", "united states of america"},
              "CA": {"canada"}}  # fmt: skip
    out = cleaning.consolidate_categories(candy["Q4: COUNTRY"], groups, missing="Other")
    assert set(out.unique()) <= {"USA", "CA", "Other"}
    assert (out[candy["Q4: COUNTRY"].str.strip().str.lower() == "usa"] == "USA").all()
    assert (out[candy["Q4: COUNTRY"].isna()] == "Other").all()
    kept = cleaning.consolidate_categories(pd.Series(["UK", None, "usa "]), groups, other=None)
    assert kept.iloc[0] == "UK" and pd.isna(kept.iloc[1]) and kept.iloc[2] == "USA"


def test_coerce_numeric_with_range(candy):
    out = cleaning.coerce_numeric(candy["Q3: AGE"], upper=100)
    assert out.dtype == "float64"
    assert out.max() <= 100
    typed_text = candy["Q3: AGE"] == "old enough"
    assert out[typed_text].isna().all()
    assert cleaning.coerce_numeric(pd.Series(["5", "x", "50"]), lower=10).tolist()[2] == 50


def test_bin_with_unknown_puts_unknown_last():
    ages = pd.Series([10, 30, np.nan, 70])
    out = cleaning.bin_with_unknown(ages, [-np.inf, 17, 55, np.inf], ["young", "mid", "old"])
    assert list(out.cat.categories) == ["young", "mid", "old", "unknown"]
    assert out.tolist() == ["young", "mid", "unknown", "old"]
    first = cleaning.bin_with_unknown(ages, [0, 50, 100], ["a", "b"], unknown_first=True)
    assert list(first.cat.categories) == ["unknown", "a", "b"]


# Coded answers

FRIES = {
    "map": {555: 0, 300: 1 / 60},
    "ranges": [
        cleaning.CodeRange(101, 199, lambda code: code - 100),
        (201, 299, lambda code: (code - 200) / 7),
        (301, 399, lambda code: (code - 300) / 30),
    ],
    "missing": [777, 999],
}
WEIGHT = {
    "ranges": [
        (50, 776, lambda code: code),
        (9023, 9352, lambda code: ((code - 9000) * 2.20462).round()),
    ],
    "missing": [7777, 9999],
}


def test_recode_frequency_codes():
    codes = pd.Series([101, 203, 330, 300, 555, 777, np.nan, 450])
    out = cleaning.recode(codes, FRIES)
    expected = [1, 3 / 7, 1, 1 / 60, 0, np.nan, np.nan, np.nan]
    assert np.allclose(out, expected, equal_nan=True)


def test_recode_categories_and_units(brfss):
    income = cleaning.recode(
        brfss["INCOME3"],
        {"map": {i: f"level {i}" for i in range(1, 12)}, "missing": [77, 99],
         "categories": [f"level {i}" for i in range(1, 12)], "ordered": True},
    )  # fmt: skip
    assert income.cat.ordered
    assert income.isna().sum() == brfss["INCOME3"].isin([77, 99]).sum()
    weight = cleaning.recode(brfss["WEIGHT2"], WEIGHT)
    in_kg = brfss["WEIGHT2"].between(9023, 9352)
    assert np.allclose(weight[in_kg], ((brfss["WEIGHT2"][in_kg] - 9000) * 2.20462).round())
    assert weight[brfss["WEIGHT2"].isin([7777, 9999])].isna().all()
    assert weight.dropna().between(50, 776).all()


def test_recode_with_codebook_and_report(brfss):
    codebook = {"BPHIGH6": {"map": {1: 1, 2: 0, 3: 0, 4: 1}, "missing": [7, 9]},
                "WEIGHT2": WEIGHT, "FRENCHF1": FRIES}  # fmt: skip
    out = cleaning.recode_with_codebook(brfss, codebook)
    assert list(out.columns) == list(codebook)
    assert out.notna().all().all()
    assert set(out["BPHIGH6"].unique()) <= {0.0, 1.0}
    kept = cleaning.recode_with_codebook(brfss, codebook, dropna=False)
    assert len(kept) == len(brfss)

    report = cleaning.codebook_report(brfss, codebook)
    totals = report[["valid", "don't know / refused", "blank", "unexpected"]].sum(axis=1)
    assert (totals == len(brfss)).all()
    assert report.loc["BPHIGH6", "don't know / refused"] == brfss["BPHIGH6"].isin([7, 9]).sum()


# Outliers


def test_outlier_bounds_match_definitions():
    values = pd.Series(np.random.default_rng(0).normal(50, 10, 500))
    q1, q3 = np.percentile(values, [25, 75])
    iqr = q3 - q1
    assert np.allclose(cleaning.outlier_bounds(values, "iqr"), (q1 - 1.5 * iqr, q3 + 1.5 * iqr))

    mean, std = values.mean(), values.std()
    assert np.allclose(cleaning.outlier_bounds(values, "3sd"), (mean - 3 * std, mean + 3 * std))
    with pytest.raises(ValueError):
        cleaning.outlier_bounds(values, "zscore")


def test_outlier_rule_chosen_by_skewness():
    rng = np.random.default_rng(1)
    symmetric = pd.Series(rng.normal(0, 1, 2000))
    skewed = pd.Series(rng.lognormal(0, 0.8, 2000))
    assert cleaning.choose_outlier_rule(symmetric) == "3sd"
    assert cleaning.choose_outlier_rule(skewed) == "iqr"
    table = cleaning.compare_outlier_rules(skewed)
    assert list(table.index) == ["none", "3sd", "iqr"]
    assert table.loc["iqr", "removed"] > table.loc["3sd", "removed"] > 0
