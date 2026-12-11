"""The feedback context experiment still says, wherever someone meets it, that it is unfinished."""

from __future__ import annotations

import json
import re

import dskit.feedback
from dskit import settings

ROOT = settings.ROOT
EXAMPLE = ROOT / "examples" / "13-experimental" / "feedback-context-pipeline"
STATUS = ("experiment", "work in progress", "may change without notice", "invented data")


def says_status(text: str) -> bool:
    text = " ".join(text.lower().split())
    return all(phrase in text for phrase in STATUS)


def test_the_example_readme_opens_with_the_status_lines():
    text = (EXAMPLE / "README.md").read_text(encoding="utf-8")
    opening = text.split("\n## ", 1)[0]
    assert says_status(opening)
    assert "What works today:" in opening
    assert "What is not built yet:" in opening


def test_the_notebook_says_it_in_its_first_cell():
    cells = json.loads((EXAMPLE / "notebook.ipynb").read_text(encoding="utf-8"))["cells"]
    assert says_status("".join(cells[0]["source"]))
    source = (EXAMPLE / "notebook.py").read_text(encoding="utf-8")
    first = re.split(r"\n# %%", source.split("# %% [markdown]", 1)[1], maxsplit=1)[0]
    assert says_status("\n".join(line.lstrip("# ") for line in first.splitlines()))


def test_the_package_and_the_indexes_say_it():
    assert says_status(dskit.feedback.__doc__)
    for page in ("README.md", "docs/index.md", "docs/commands.md"):
        text = (ROOT / page).read_text(encoding="utf-8").lower()
        line = next(line for line in text.splitlines() if "feedback context pipeline" in line)
        assert says_status(line), page
