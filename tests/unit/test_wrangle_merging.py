from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dskit.data import synthetic
from dskit.wrangle import merging


@pytest.fixture
def small():
    """Tiny sets, themes, inventories, and minifigs tables you can check by hand."""
    themes = pd.DataFrame(
        {"id": [1, 2, 3], "name": ["Town", "Space", "Town"], "parent_id": [np.nan, np.nan, 1]}
    )
    sets = pd.DataFrame(
        {
            "set_num": ["a-1", "b-1", "c-1", "d-1"],
            "name": ["Station", "Rocket", "Station", "Car"],
            "year": [1985, 1985, 1990, 1985],
            "theme_id": [1, 2, 3, 3],
            "num_parts": [100, 300, 250, 40],
        }
    )
    inventories = pd.DataFrame(
        {"id": [10, 11, 12, 13, 14], "version": [1, 1, 1, 2, 1],
         "set_num": ["a-1", "b-1", "c-1", "c-1", "d-1"]}
    )  # fmt: skip
    inventory_minifigs = pd.DataFrame(
        {"inventory_id": [10, 11, 12, 13, 14], "fig_num": ["f1", "f2", "f1", "f3", "f1"],
         "quantity": [1, 2, 1, 1, 3]}
    )  # fmt: skip
    minifigs = pd.DataFrame(
        {"fig_num": ["f1", "f2", "f3"], "name": ["Cop", "Astronaut", "Driver"],
         "num_parts": [4, 5, 4]}
    )  # fmt: skip
    inventory_parts = pd.DataFrame(
        {"inventory_id": [10, 10, 12], "part_num": ["p1", "p2", "p1"], "color_id": [0, 4, 0],
         "quantity": [5, 2, 7], "is_spare": [False, False, True]}
    )  # fmt: skip
    parts = pd.DataFrame({"part_num": ["p1", "p2"], "name": ["Brick", "Plate"]})
    colors = pd.DataFrame({"id": [0, 4], "name": ["Black", "Red"], "num_parts": [9, 9]})
    return {
        "themes": themes, "sets": sets, "inventories": inventories,
        "inventory_minifigs": inventory_minifigs, "minifigs": minifigs,
        "inventory_parts": inventory_parts, "parts": parts, "colors": colors,
    }  # fmt: skip


def test_themes_in_year(small):
    out = merging.themes_in_year(small, 1985)
    assert list(out.columns) == ["theme_id", "theme_name", "sets"]
    assert out["theme_id"].tolist() == [2, 1, 3]  # ties sorted by name
    assert out["sets"].tolist() == [1, 1, 1]
    assert merging.themes_in_year(small, 1990)["theme_name"].tolist() == ["Town"]


def test_sets_in_theme_covers_every_id(small):
    out = merging.sets_in_theme(small, "Town")
    assert out["set_num"].tolist() == ["c-1", "a-1", "d-1"]
    assert set(out["theme_id"]) == {1, 3}


def test_theme_of_set(small):
    assert merging.theme_of_set(small, "b-1") == "Space"
    assert merging.theme_of_set(small, "zzz") is None


def test_largest_set_named(small):
    assert merging.largest_set_named(small, "Station") == "c-1"
    with pytest.raises(KeyError):
        merging.largest_set_named(small, "Castle")


def test_minifigs_in_set_respects_version(small):
    version_1 = merging.minifigs_in_set(small, "c-1", 1)
    version_2 = merging.minifigs_in_set(small, "c-1", 2)
    assert version_1["fig_num"].tolist() == ["f1"] and version_2["fig_num"].tolist() == ["f3"]
    assert list(version_1.columns) == ["fig_num", "minifig_name", "minifig_parts", "quantity"]


def test_minifigs_in_theme(small):
    out = merging.minifigs_in_theme(small, 3)
    assert out["fig_num"].tolist() == ["f1", "f3"]
    assert out["minifig_name"].tolist() == ["Cop", "Driver"]
    assert out["sets"].tolist() == [2, 1]


def test_sets_with_minifig(small):
    out = merging.sets_with_minifig(small, "f1")
    assert out["set_num"].tolist() == ["a-1", "d-1", "c-1"]
    assert list(out.columns) == ["set_num", "version", "set_name", "year", "quantity"]


def test_parts_list(small):
    out = merging.parts_list(small, "a-1", 1)
    assert out["part_num"].tolist() == ["p1", "p2"]
    assert out["color"].tolist() == ["Black", "Red"]
    assert out["part_name"].tolist() == ["Brick", "Plate"]
    assert out["quantity"].sum() == 7
    assert merging.parts_list(small, "a-1", 2).empty


def test_filter_first_matches_join_then_filter(small):
    full = small["sets"].merge(small["themes"], left_on="theme_id", right_on="id")
    expected = sorted(full.loc[full["year"] == 1985, "theme_id"].unique().tolist())
    assert sorted(merging.themes_in_year(small, 1985)["theme_id"].tolist()) == expected


def test_theme_roots(small):
    roots = merging.theme_roots(small["themes"])
    assert roots.to_dict() == {1: 1, 2: 2, 3: 1}


def test_theme_roots_multilevel():
    themes = pd.DataFrame(
        {"id": [1, 2, 3, 4], "name": list("abcd"), "parent_id": [np.nan, 1, 2, 3]}
    )
    assert merging.theme_roots(themes).tolist() == [1, 1, 1, 1]


def test_lookups_on_synthetic_catalog():
    lego = synthetic.make("lego")
    sets, themes = lego["sets"], lego["themes"]
    year = int(sets["year"].iloc[0])
    assert len(merging.themes_in_year(lego, year)) >= 1
    fig_num = lego["inventory_minifigs"]["fig_num"].iloc[0]
    assert len(merging.sets_with_minifig(lego, fig_num)) >= 1
    roots = merging.theme_roots(themes)
    assert set(roots) <= set(themes.loc[themes["parent_id"].isna(), "id"])


def test_key_coverage(small):
    coverage = merging.key_coverage(small["sets"], small["themes"], "theme_id", "id")
    assert coverage == {"left_rows": 4, "matched_share": 1.0, "unmatched_keys": 0,
                        "left_missing_keys": 0, "right_key_unique": True}  # fmt: skip
    coverage = merging.key_coverage(
        small["inventory_minifigs"], small["inventories"], "inventory_id", "id"
    )
    assert coverage["right_key_unique"]
    coverage = merging.key_coverage(small["sets"], small["inventories"], "set_num")
    assert not coverage["right_key_unique"]
    partial = merging.key_coverage(
        small["inventories"], small["inventory_parts"], "id", "inventory_id"
    )
    assert partial["matched_share"] == pytest.approx(2 / 5)
    assert partial["unmatched_keys"] == 3


def test_chain_merge(small):
    frame, log = merging.chain_merge(
        small,
        "sets",
        [
            {"table": "themes", "left_on": "theme_id", "right_on": "id",
             "columns": ["id", "name"], "suffix": "_theme"},
            {"table": "inventories", "left_on": "set_num", "how": "left"},
        ],
    )  # fmt: skip
    assert len(frame) == 5  # c-1 has two inventory versions
    assert "name_theme" in frame.columns
    assert log["rows"].tolist() == [4, 4, 5]
    assert log["right_key_unique"].tolist() == [True, True, False]


def test_normalize_names():
    tables = synthetic.make("survivor")
    out = merging.normalize_names(tables)
    assert "castaway_details" in out and "season_summary" in out
    assert "castaway_id" in out["castaways"].columns
    assert "Castaway Id" in tables["Castaways"].columns  # input left untouched
    assert merging.normalize_name(" Vote History ") == "vote_history"


def test_split_and_encode_letters():
    codes = pd.Series(["ENFP", "ISTJ", None, "ESFJ"])
    out = merging.split_and_encode_letters(codes, "ENFP", ["a", "b", "c", "d"])
    assert out.loc[0].tolist() == [1, 1, 1, 1]
    assert out.loc[1].tolist() == [0, 0, 0, 0]
    assert out.loc[2].isna().all()
    assert out.loc[3].tolist() == [1, 0, 1, 0]
    # same result as comparing each position with a vectorized string slice
    for i, letter in enumerate("ENFP"):
        expected = (codes.str[i] == letter).astype(int)[codes.notna()]
        assert np.allclose(out.iloc[:, i].dropna(), expected)
    with pytest.raises(ValueError):
        merging.split_and_encode_letters(codes, "EN", ["a"])


def test_key_coverage_counts_left_rows_with_a_missing_key():
    left = pd.DataFrame({"key": [1, np.nan, np.nan, 9]})
    right = pd.DataFrame({"key": [1, np.nan], "name": ["one", "blank"]})
    coverage = merging.key_coverage(left, right, "key")
    assert coverage["left_missing_keys"] == 2
    _, log = merging.chain_merge({"left": left, "right": right}, "left", [
        {"table": "right", "left_on": "key"}])  # fmt: skip
    assert log["left_missing_keys"].tolist() == [0, 2]


def test_normalize_names_trims_and_accepts_number_columns():
    tables = {" My Sheet ": pd.DataFrame(columns=[" Full Name ", 2020])}
    out = merging.normalize_names(tables)
    assert list(out["my_sheet"].columns) == ["full_name", "2020"]


def test_split_and_encode_letters_rejects_a_code_of_the_wrong_length():
    with pytest.raises(ValueError, match="'EN' has 2 letters"):
        merging.split_and_encode_letters(pd.Series(["EN"]), "ENFP", list("abcd"))
