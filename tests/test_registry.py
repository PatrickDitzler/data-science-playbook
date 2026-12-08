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
    entry = registry.get(name)
    assert entry.kind in registry.KINDS
    assert entry.returns in registry.RETURNS
    assert entry.source and entry.license
    assert isinstance(entry.commit_sample, bool)
    assert name in synthetic.FACTORIES, f"no synthetic factory for {name}"
    if entry.kind == "local":
        assert entry.local_file and name in loaders.LOCAL_READERS
    else:
        assert name in loaders.FETCHERS, f"no fetcher for {name}"


@pytest.mark.parametrize("name", NAMES)
def test_synthetic_shape_matches_registry(name):
    made = synthetic.make(name, n=50)
    expected = registry.get(name).returns
    if expected == "frame":
        assert isinstance(made, pd.DataFrame) and len(made) > 0
        assert made.attrs.get("synthetic") is True
    elif expected == "tables":
        assert isinstance(made, dict)
        assert all(isinstance(table, pd.DataFrame) for table in made.values())
    else:
        assert isinstance(made, dict) and {"x_train", "y_train", "x_test", "y_test"} <= set(made)


@pytest.mark.parametrize("name", NAMES)
def test_sample_matches_synthetic_schema(name):
    if not registry.get(name).has_sample():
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
