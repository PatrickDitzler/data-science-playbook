"""A kernel that dies while starting gets one fresh start, and other errors are not retried."""

from __future__ import annotations

import nbclient
import pytest

from dskit import nbrun


class FlakyClient:
    calls = 0

    def __init__(self, nb, **kwargs):
        self.nb = nb

    def execute(self, **kwargs):
        type(self).calls += 1
        if type(self).calls == 1:
            raise RuntimeError("Kernel died before replying to kernel_info")


def test_kernel_start_is_retried_once(tmp_path, monkeypatch):
    source = tmp_path / "demo.py"
    source.write_text("# %%\nx = 1\n", encoding="utf-8")
    monkeypatch.setattr(nbclient, "NotebookClient", FlakyClient)
    FlakyClient.calls = 0
    nbrun.execute(source, fast=True)
    assert FlakyClient.calls == 2


def test_other_errors_are_not_retried(tmp_path, monkeypatch):
    class Broken(FlakyClient):
        def execute(self, **kwargs):
            raise RuntimeError("something else")

    source = tmp_path / "demo.py"
    source.write_text("# %%\nx = 1\n", encoding="utf-8")
    monkeypatch.setattr(nbclient, "NotebookClient", Broken)
    with pytest.raises(RuntimeError, match="something else"):
        nbrun.execute(source, fast=True)
