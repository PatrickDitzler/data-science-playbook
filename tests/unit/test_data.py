from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from dskit import settings
from dskit.data import loaders, registry, samples, synthetic
from dskit.data.loaders import _strip_gutenberg, split_shakespeare_works


@pytest.fixture
def tmp_data(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "RAW_DIR", tmp_path / "raw")
    monkeypatch.setattr(settings, "SAMPLE_DIR", tmp_path / "sample")
    return tmp_path


def test_synthetic_is_deterministic():
    first = synthetic.make("student_performance", n=30, seed=1)
    second = synthetic.make("student_performance", n=30, seed=1)
    pd.testing.assert_frame_equal(first, second)


def test_fast_mode_uses_stand_in(tmp_data):
    frame = loaders.load_dataset("insurance_claims", fast=True)
    assert loaders.is_stand_in(frame)
    assert len(frame) <= settings.MAX_ROWS


def test_cache_round_trip_frame(tmp_data):
    frame = synthetic.make("tips", n=25)
    loaders.cache_dataset("tips", frame)
    assert registry.get("tips").is_cached()
    loaded = loaders.load_dataset("tips", fast=False, download=False)
    assert loaded.shape == frame.shape


def test_cache_round_trip_tables(tmp_data):
    tables = synthetic.make("lego", n=40)
    loaders.cache_dataset("lego", tables)
    loaded = loaders.load_dataset("lego", fast=False, download=False)
    assert set(loaded) == set(tables)


def test_cache_round_trip_arrays(tmp_data):
    arrays = synthetic.make("cifar10", n=20)
    loaders.cache_dataset("cifar10", arrays)
    loaded = loaders.load_dataset("cifar10", fast=False, download=False)
    np.testing.assert_array_equal(loaded["y_train"], arrays["y_train"])


def test_unavailable_falls_back_or_raises(tmp_data, monkeypatch, capsys):
    frame = loaders.load_dataset("employee_attrition", fast=False)
    assert loaders.is_stand_in(frame)
    assert "import-data" in capsys.readouterr().out
    monkeypatch.setattr(settings, "STRICT", True)
    with pytest.raises(loaders.DataUnavailable):
        loaders.load_dataset("employee_attrition", fast=False)


def test_fetch_does_not_save_a_fallback(tmp_data, monkeypatch):
    from dskit.data import github_issues

    def no_network(*args, **kwargs):
        raise OSError("no network")

    posts = pd.DataFrame({"text": ["a post"], "category": ["x"], "period": ["earlier"]})
    monkeypatch.setattr(github_issues, "fetch_issues", no_network)
    monkeypatch.setattr(loaders, "_newsgroup_feedback", lambda: posts.copy())
    frame = loaders.fetch("customer_feedback")
    assert frame["text"].tolist() == ["a post"]
    assert not registry.get("customer_feedback").is_cached()
    monkeypatch.setattr(settings, "STRICT", True)
    with pytest.raises(loaders.DataUnavailable, match="VS Code"):
        loaders.load_dataset("customer_feedback", fast=False)


def test_fetch_command_reports_substitutes_as_failures(tmp_data, monkeypatch, capsys):
    import sys

    from dskit import fetch_data

    posts = pd.DataFrame({"text": ["a post"]})
    posts.attrs["fallback"] = True
    monkeypatch.setitem(loaders.FETCHERS, "customer_feedback", lambda: posts)
    monkeypatch.setattr(sys, "argv", ["fetch", "--only", "customer_feedback"])
    assert fetch_data.main() == 1
    assert "FAILED customer_feedback" in capsys.readouterr().out


def test_load_table_keeps_dataset_options_out_of_file_readers(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "MAX_ROWS", 1)
    path = tmp_path / "my-table.csv"
    path.write_text("id;value\n1;a\n2;b\n", encoding="utf-8")
    table = loaders.load_table(path, fast=True, download=False, sep=";")
    assert table["value"].tolist() == ["a", "b"]
    assert len(loaders.load_table("air_passengers", fast=True, download=False)) == 1


def test_stand_in_images_share_class_colors_between_train_and_test():
    arrays = synthetic.make("cifar10", n=2000)

    def class_color(images, labels):
        return images[labels == 0].mean(axis=(0, 1, 2))

    gap = class_color(arrays["x_train"], arrays["y_train"]) - class_color(
        arrays["x_test"], arrays["y_test"]
    )
    assert np.abs(gap).max() < 10  # gray levels, of 255


def test_stand_in_covertype_spreads_its_rare_rows():
    frame = synthetic.make("covertype", n=200)
    rare = np.flatnonzero(frame["cover_type"] == 4)
    assert len(rare) >= 2
    assert rare[:2].tolist() != [0, 1]


def test_stand_in_feedback_has_the_listed_columns():
    frame = synthetic.make("customer_feedback", n=50)
    assert list(frame.columns) == ["text", "date", "category", "labels", "period"]


def test_sample_rules(tmp_data):
    with pytest.raises(ValueError):
        samples.make_sample("insurance_claims", synthetic.make("insurance_claims"))
    reviews = synthetic.make("imdb_reviews", n=2000)
    sample = samples.make_sample("imdb_reviews", reviews)
    assert len(sample) == 500 and sample["label"].value_counts().nunique() == 1


def test_lego_sample_is_consistent():
    tables = synthetic.make("lego", n=4000)
    subset = samples._lego_subset(tables)
    assert len(subset["sets"]) == samples.LEGO_SETS
    assert set(subset["inventories"]["set_num"]) <= set(subset["sets"]["set_num"])
    assert set(subset["inventory_parts"]["inventory_id"]) <= set(subset["inventories"]["id"])


def test_shakespeare_split():
    text = (
        "header\n*** START OF THE PROJECT ***\nContents\n\n    ONE PLAY\n    TWO PLAY\n\n\n"
        "ONE PLAY\nfirst body\nTWO PLAY\nsecond body\n*** END OF THE PROJECT ***\nlicense"
    )
    works = split_shakespeare_works(_strip_gutenberg(text))
    assert works["work"].tolist() == ["ONE PLAY", "TWO PLAY"]
    assert works.loc[1, "text"] == "second body"


def test_import_names_missing_columns_and_skipped_datasets(tmp_data, capsys):
    from dskit import import_local_data

    folder = tmp_data / "mine"
    folder.mkdir()
    frame = synthetic.make("employee_attrition", n=30)
    dropped = frame.columns[-1]
    frame.drop(columns=dropped).to_csv(folder / "employee_attrition.csv", index=False)
    code = import_local_data.main(["--from", str(folder), "--only", "employee_attrition", "tips"])
    out = capsys.readouterr().out
    assert code == 0 and registry.get("employee_attrition").is_cached()
    assert f"has no {dropped}," in out
    assert "skipped tips" in out
