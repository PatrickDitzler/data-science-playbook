"""The README's counts of worked examples and templates match the folders."""

from __future__ import annotations

import re

from dskit import settings

ROOT = settings.ROOT


def stated(label: str) -> int:
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    match = re.search(rf"^- (\d+) {label}\.$", text, flags=re.MULTILINE)
    assert match, f"README.md has no line '- N {label}.'"
    return int(match.group(1))


def test_readme_counts_every_worked_example():
    examples = list(ROOT.glob("examples/*/*/notebook.py"))
    assert stated("worked examples") == len(examples)


def test_readme_counts_every_template():
    templates = list(ROOT.glob("templates/*/*.py"))
    assert stated("templates") == len(templates)
