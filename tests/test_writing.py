"""The writing rules in ai/skills/write-clearly.md, checked cheaply on markdown, code, and config."""

from __future__ import annotations

import re
import shutil
import subprocess
from functools import cache

import pytest

from dskit import settings

ROOT = settings.ROOT
if not (ROOT / ".git").exists() or shutil.which("git") is None:
    pytest.skip(
        "Git file and history checks require a clone. See docs/setup.md.", allow_module_level=True
    )
#: the skill lists the banned words itself
EXEMPT = {"ai/skills/write-clearly.md"}
BANNED = re.compile(
    r"\b(delve|leverage|utilize|robust|seamless(?:ly)?|powerful|crucial|comprehensive|simply|"
    r"easily|obviously|of course|best practices|under the hood|game-changer|cutting-edge|"
    r"state-of-the-art|it's worth noting|it's important to note)\b",
    re.IGNORECASE,
)
BRITISH = re.compile(
    r"\b(colours?|behaviours?|favour\w*|organis(?:e|ed|es|er|ers|ing|ation|ations)\b|summaris\w*|"
    r"recognis\w*|visualis\w*|vectoris\w*|initialis\w*|randomis\w*|utilis\w*|"
    r"realis(?:e|ed|es|ing|ation)\b|characteris(?:e|ed|es|ing|ation)\b|catalogue|licences?|"
    r"modelling|labelled|centres?|centred|analysed?|normalis\w*|"
    r"optimis(?:e|ed|es|er|ers|ing|ation|ations)\b|standardis\w*|minimis\w*|maximis\w*|categoris\w*|memoris\w*|generalis\w*|"
    r"prioritis\w*|regularis\w*|learnt|whilst|towards|afterwards|enrolments?|tokenis\w*|"
    r"labelling|maths|honours?|cancell(?:ed|ing))\b",
    re.IGNORECASE,
)
#: stock call-out lines dropped into a page; say a pointer once, in a sentence that fits
CALLOUT = re.compile(
    r"unknown word\?|unfamiliar word\?|new to (?:this|these) (?:word|term)s?\?|"
    r"^\W*(?:see|check) the glossary\W*$|^\W*terms: \[glossary\]|^\W*(?:tip|note|reminder|pro tip)\W*:",
    re.IGNORECASE | re.MULTILINE,
)
README_HEADINGS = ["What you'll learn", "Result", "Files and data", "Terms"]


def markdown_files():
    tracked = subprocess.run(
        ["git", "ls-files", "*.md"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [path for path in tracked if path not in EXEMPT]


def prose(text: str) -> str:
    """The text a reader sees as words: no code, no link targets, no inline code."""
    text = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\]\([^)]*\)", "]", text)
    return re.sub(r"https?://\S+", "", text)


def slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", heading.strip().lower()).replace(" ", "-")


@pytest.mark.parametrize("path", markdown_files())
def test_no_banned_words_or_british_spelling(path):
    text = prose((ROOT / path).read_text(encoding="utf-8"))
    assert not BANNED.findall(text), f"{path}: banned words {BANNED.findall(text)}"
    assert not BRITISH.findall(text), f"{path}: British spelling {BRITISH.findall(text)}"


def code_and_config_files():
    tracked = subprocess.run(
        ["git", "ls-files", "*.py", "*.toml"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    return [path for path in tracked if path != "tests/test_writing.py"]


@cache  # one git call for the whole run, not one per file
def repo_names() -> set[str]:
    """Every folder and file name in the repo, with and without its extension, in lower case."""
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True
    ).stdout.split()
    names = set()
    for path in tracked:
        for part in path.split("/"):
            names.update({part.lower(), part.rsplit(".", 1)[0].lower()})
    return names


def code_words(text: str, names: set[str]) -> str:
    """The words in a code or config file, without URLs, inline code, or folder and file names.

    A folder or file such as vectorisation_benchmark keeps its existing spelling.
    """
    text = re.sub(r"https?://\S+", " ", text)
    # a written-out line break or tab (backslash n or t) is not the first letter of a word
    text = re.sub(r"\\[nt]", " ", text)
    # inline code on one line, such as dplyr's `summarise`, is a name, not a word
    text = re.sub(r"`[^`\n]*`", " ", text)
    return re.sub(
        r"[\w.-]+", lambda word: " " if word.group().lower() in names else word.group(), text
    )


@pytest.mark.parametrize("path", code_and_config_files())
def test_no_british_spelling_in_code_or_config(path):
    """Printed text, plot labels, comments, identifiers, and descriptions use US spelling too."""
    text = code_words((ROOT / path).read_text(encoding="utf-8"), repo_names())
    assert not BRITISH.findall(text), f"{path}: British spelling {BRITISH.findall(text)}"


def test_glossary_links_resolve():
    glossary = (ROOT / "docs" / "glossary.md").read_text(encoding="utf-8")
    anchors = {slug(h) for h in re.findall(r"^#+ (.+)$", glossary, re.MULTILINE)}
    sources = [*ROOT.glob("examples/*/*/notebook.py"), *ROOT.glob("templates/*/*.py")]
    files = markdown_files() + [source.relative_to(ROOT).as_posix() for source in sources]

    broken = []
    for path in files:
        text = (ROOT / path).read_text(encoding="utf-8")
        for anchor in re.findall(r"glossary\.md#([\w-]+)", text):
            if anchor not in anchors:
                broken.append(f"{path}: #{anchor}")
    assert not broken, broken


@pytest.mark.parametrize(
    "readme", sorted(ROOT.glob("examples/*/*/README.md")), ids=lambda p: p.parent.name
)
def test_example_readme_has_the_standard_headings(readme):
    found = re.findall(r"^## (.+)$", readme.read_text(encoding="utf-8"), re.MULTILINE)
    assert found == README_HEADINGS, f"{readme.parent.name}: {found}"


def text_files():
    sources = subprocess.run(
        ["git", "ls-files", "examples/*.py", "templates/*.py", "app/*.py"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.split()
    return markdown_files() + sources


@pytest.mark.parametrize("path", text_files())
def test_no_stock_callout_lines(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    assert not CALLOUT.findall(text), f"{path}: stock call-out {CALLOUT.findall(text)}"


GLOSSARY_LINK = re.compile(r"\[([^\]]+)\]\((?:\.\./)*(?:docs/)?glossary\.md(?:#[\w-]+)?\)")


@pytest.mark.parametrize("path", text_files())
def test_each_term_is_linked_once_per_file(path):
    text = (ROOT / path).read_text(encoding="utf-8")
    linked = [match.group(1).lower().strip("`") for match in GLOSSARY_LINK.finditer(text)]
    # "model" and "models" count as the same term
    words = [re.sub(r"(?<!s)s$", "", word) for word in linked]
    repeats = sorted({word for word in words if words.count(word) > 1})
    assert not repeats, f"{path}: glossary links repeated for {repeats}"
