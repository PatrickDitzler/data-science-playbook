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
        "ONE PLAY\nfirst body\nTWO PLAY\nsecond body\n*** END OF THE PROJECT ***\nlicence"
    )
    works = split_shakespeare_works(_strip_gutenberg(text))
    assert works["work"].tolist() == ["ONE PLAY", "TWO PLAY"]
    assert works.loc[1, "text"] == "second body"
