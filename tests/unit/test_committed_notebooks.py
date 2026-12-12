"""Every committed .ipynb is a real run of its .py source, not a hand edit.

The checks: the cells match the source, every code cell ran, every number in a Findings
cell is in the notebook's own outputs, and `metrics.json` agrees with the outputs too.
"""

from __future__ import annotations

import json
import re

import jupytext
import pytest

from dskit import nbrun, settings

SOURCES = nbrun.notebook_sources()
BUILT = [path for path in SOURCES if path.with_suffix(".ipynb").exists()]
METRICS = sorted(settings.ROOT.glob("examples/*/*/metrics.json"))

#: Check decimals, scientific notation, and integers with at least three digits.
QUOTED_RE = re.compile(
    r"(?<![\w.])(\d+(?:\.\d+)?e[-+]?\d+|\d[\d,]*\.\d+|\d{1,3}(?:,\d{3})+|\d{3,})(?!\w)"
)
NUMBER_RE = re.compile(r"\d[\d,]*(?:\.\d+)?(?:e[-+]\d+)?")
YEAR_RE = re.compile(r"(19|20)\d\d")
#: HTML markup: style and script blocks with their content, then any other tag
MARKUP_RE = re.compile(r"<(style|script)\b.*?</\1>|<[^>]+>", re.DOTALL | re.IGNORECASE)


def _id(path):
    return path.relative_to(settings.ROOT).with_suffix("").as_posix()


def _load(source):
    return json.loads(source.with_suffix(".ipynb").read_text(encoding="utf-8"))


def _output_numbers(notebook: dict) -> list[str]:
    """Every number printed by the notebook: streams, plain text, and HTML tables.

    HTML markup is dropped first, so a number inside a tag, such as a border width, does
    not count as printed.
    """
    chunks = []
    for cell in notebook["cells"]:
        for output in cell.get("outputs", []):
            chunks.append("".join(output.get("text", [])))
            for mime, value in output.get("data", {}).items():
                if mime.startswith("text/"):
                    text = value if isinstance(value, str) else "".join(value)
                    chunks.append(MARKUP_RE.sub(" ", text) if mime == "text/html" else text)
    return NUMBER_RE.findall("\n".join(chunks))


def test_numbers_inside_html_markup_do_not_count_as_printed():
    html = (
        "<style scoped>.dataframe td { padding: 7px; }</style>"
        '<table border="3" class="dataframe"><tr><td colspan="2">0.25</td></tr></table>'
    )
    notebook = {"cells": [{"outputs": [{"data": {"text/html": [html], "text/plain": "x 12"}}]}]}
    assert sorted(_output_numbers(notebook)) == ["0.25", "12"]


def test_every_notebook_source_has_a_built_notebook():
    missing = [_id(path) for path in SOURCES if not path.with_suffix(".ipynb").exists()]
    assert not missing, f"sources with no .ipynb beside them: {missing}. Run uv run poe build"


def _decimals(text: str) -> int:
    """Decimal places, so 5.16e-04 has 6."""
    mantissa, _, exponent = text.partition("e")
    places = len(mantissa.split(".")[1]) if "." in mantissa else 0
    return max(0, places - int(exponent or 0))


def _rounds_to(precise: str, shown: str) -> bool:
    """True when ``shown`` is ``precise`` rounded to the decimals ``shown`` has.

    A share may be shown as a percentage, so 0.9124 rounds to 91.2, and the other way round.
    """
    exact = float(precise.replace(",", ""))
    rounded = float(shown.replace(",", ""))
    # Scale the rounding allowance with the last digit, even for tiny probabilities.
    tolerance = (0.5 + 1e-9) * 10 ** -_decimals(shown)
    gaps = [abs(exact - rounded), abs(exact * 100 - rounded), abs(exact - rounded * 100)]
    return min(gaps) <= tolerance


def test_scientific_notation_requires_a_matching_output():
    assert QUOTED_RE.findall("gap 2.3e-15, at most 3e-10.") == ["2.3e-15", "3e-10"]
    assert _rounds_to("2.907741e-10", "3e-10")
    assert not _rounds_to("0", "2.3e-15")
    assert not _rounds_to("1.9e-15", "2.3e-15")


@pytest.mark.parametrize("source", BUILT, ids=[_id(path) for path in BUILT])
def test_notebook_was_executed_from_its_source(source):
    built = _load(source)
    code = [cell for cell in built["cells"] if cell["cell_type"] == "code"]
    unrun = [i for i, cell in enumerate(code) if cell.get("execution_count") is None]
    assert not unrun, f"code cells never run: {unrun}. Rebuild with uv run poe build"

    expected = [(cell.cell_type, cell.source) for cell in jupytext.read(source).cells]
    actual = [(cell["cell_type"], "".join(cell["source"])) for cell in built["cells"]]
    assert actual == expected, "the .ipynb cells (code or markdown) differ from notebook.py"


@pytest.mark.parametrize("source", BUILT, ids=[_id(path) for path in BUILT])
def test_findings_numbers_are_in_the_outputs(source):
    """Every number quoted under "## Findings" was printed by the same notebook.

    Years (1900 to 2099) are skipped. A sum or difference of printed numbers fails too:
    print it, so a reader can see where it came from.
    """
    built = _load(source)
    printed = _output_numbers(built)
    missing = []
    for cell in built["cells"]:
        text = "".join(cell["source"])
        if cell["cell_type"] != "markdown" or not text.lstrip().startswith("## Findings"):
            continue
        for claim in QUOTED_RE.findall(text):
            is_year = YEAR_RE.fullmatch(claim)
            if not is_year and not any(_rounds_to(number, claim) for number in printed):
                missing.append(claim)
    assert not missing, f"Findings numbers not in any output of this notebook: {missing}"


def _numbers(value, key=""):
    """(key, number as text) for every number in a parsed JSON value."""
    if isinstance(value, dict):
        for name, item in value.items():
            yield from _numbers(item, name)
    elif isinstance(value, list):
        for item in value:
            yield from _numbers(item, key)
    elif isinstance(value, int | float) and not isinstance(value, bool):
        yield key, repr(value)


def _shows(value: str, printed: str) -> bool:
    """A printed number shows ``value``: a whole number must match it exactly."""
    if _decimals(printed) == 0:
        return float(printed.replace(",", "")) == float(value)
    return _rounds_to(value, printed)


@pytest.mark.parametrize("path", METRICS, ids=[_id(path.parent) for path in METRICS])
def test_metrics_json_matches_the_notebook(path):
    """Each number in metrics.json is printed by the notebook or set in its code."""
    source = path.parent / "notebook.py"
    printed = _output_numbers(_load(source)) + NUMBER_RE.findall(source.read_text("utf-8"))
    metrics = json.loads(path.read_text(encoding="utf-8"))
    missing = [
        f"{key}={value}"
        for key, value in _numbers(metrics)
        if not any(_shows(value, number) for number in printed)
    ]
    assert not missing, f"metrics.json values not in the notebook outputs: {missing}"
