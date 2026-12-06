"""Every dataset entry is complete, and notebooks only load datasets that are listed."""

from __future__ import annotations

import re

import pandas as pd
import pytest

from dskit import nbrun, settings
from dskit.data import loaders, registry, synthetic

NAMES = registry.names()
LOAD_RE = re.compile(r"load_dataset\(\s*[\"']([\w-]+)[\"']")


@pytest.mark.parametrize("name", NAMES)
def test_entry_complete(name):
    ds = registry.get(name)
    assert ds.kind in registry.KINDS
    assert ds.returns in registry.RETURNS
    assert ds.source and ds.license
    assert isinstance(ds.commit_sample, bool)
    assert name in synthetic.FACTORIES, f"no synthetic factory for {name}"
    if ds.kind == "local":
        assert ds.local_file and name in loaders.LOCAL_READERS
    else:
        assert name in loaders.FETCHERS, f"no fetcher for {name}"


@pytest.mark.parametrize("name", NAMES)
def test_synthetic_shape_matches_registry(name):
    obj = synthetic.make(name, n=50)
    expected = registry.get(name).returns
    if expected == "frame":
        assert isinstance(obj, pd.DataFrame) and len(obj) > 0
        assert obj.attrs.get("synthetic") is True
    elif expected == "tables":
        assert isinstance(obj, dict) and all(isinstance(v, pd.DataFrame) for v in obj.values())
    else:
        assert isinstance(obj, dict) and {"x_train", "y_train", "x_test", "y_test"} <= set(obj)


@pytest.mark.parametrize("name", NAMES)
def test_sample_matches_synthetic_schema(name):
    ds = registry.get(name)
    if not ds.has_sample():
        pytest.skip("no committed sample")
    sample = loaders.stand_in(name)
    fake = synthetic.make(name, n=20)
    if isinstance(sample, pd.DataFrame):
        assert set(fake.columns) <= set(sample.columns)
    else:
        assert set(fake) <= set(sample)


def test_notebooks_use_registered_datasets():
    sources = nbrun.notebook_sources() + sorted((settings.ROOT / "app").rglob("*.py"))
    unknown = []
    for path in sources:
        for name in LOAD_RE.findall(path.read_text(encoding="utf-8")):
            if name not in NAMES:
                unknown.append(f"{path.relative_to(settings.ROOT).as_posix()}: {name}")
    assert not unknown, "unregistered datasets:\n" + "\n".join(unknown)


def test_fast_mode_never_downloads(monkeypatch):
    def boom(*args, **kwargs):
        raise AssertionError("network used in FAST mode")

    monkeypatch.setattr(loaders, "_http_get", boom)
    for name in NAMES:
        loaders.load_dataset(name, fast=True)
