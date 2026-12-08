"""Run every template and example notebook (in FAST mode unless DSKIT_FAST=0)."""

from __future__ import annotations

import os

import pytest

from dskit import nbrun, settings

SOURCES = nbrun.notebook_sources()
FAST = os.environ.get("DSKIT_FAST", "1") != "0"
#: seconds per notebook: generous, so a busy or slow computer does not fail a FAST run
TIME_LIMIT = float(os.environ.get("DSKIT_NB_TIME_LIMIT", "300"))


def _id(path):
    return path.relative_to(settings.ROOT).with_suffix("").as_posix()


@pytest.mark.skipif(not SOURCES, reason="no notebooks yet")
@pytest.mark.parametrize("source", SOURCES, ids=[_id(path) for path in SOURCES])
def test_notebook_executes(source):
    missing = nbrun.missing_optional(source)
    if missing:
        pytest.skip(f"extra not installed: {', '.join(missing)} (uv sync --inexact --all-extras)")
    uncached = nbrun.missing_network_models(source)
    if FAST and uncached:
        pytest.skip(
            f"network notebook: base model not downloaded yet ({', '.join(uncached)}). "
            "Run `uv run poe test-full` or the full build once to download it"
        )
    result = nbrun.execute(source, fast=FAST, timeout=int(TIME_LIMIT * 3))
    assert not result.warnings, "notebook emitted warnings:\n" + "\n".join(result.warnings)
    assert result.seconds < TIME_LIMIT, f"took {result.seconds:.0f}s (limit {TIME_LIMIT:.0f}s)"
