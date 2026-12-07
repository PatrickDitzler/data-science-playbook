"""The shared look of every page: header, guide blocks, panels, and metric tiles.

The text comes from content.py. Definitions for "Words used here" come from
docs/glossary.md, so the app and the docs always say the same thing.
"""

from __future__ import annotations

import re
from contextlib import contextmanager
from functools import cache

import streamlit as st
from content import EXPLAIN, PAGES, ROOT, SECTIONS

OPENING = ["What this shows", "Why it matters", "Try this", "What to look for"]
CLOSING = ["Words used here", "Use this on your own data"]
ICONS = {
    "What this shows": ":material/visibility:",
    "Why it matters": ":material/lightbulb:",
    "Try this": ":material/touch_app:",
    "What to look for": ":material/search:",
    "Words used here": ":material/menu_book:",
    "Use this on your own data": ":material/folder_copy:",
}
BY_KEY = {section["key"]: section for section in SECTIONS}

# Edge colors for cards, headers, and callouts. They match Streamlit's named colors and
# read on both the light and the dark background.
EDGES = {
    "orange": "#e0682b",
    "blue": "#3b82f6",
    "green": "#0f9d74",
    "violet": "#9b5de5",
    "yellow": "#c08a00",
    "primary": "#14a08f",
}


def apply_style() -> None:
    """Add the app's only custom CSS to the page.

    It styles containers by their key, which Streamlit turns into a class named
    st-key-<key>. A key starting "edge-<color>" gets a colored left edge. A key
    containing "tint" gets a light wash behind it.
    """
    edges = "\n".join(
        f'[class*="st-key-edge-{name}"] {{ border-left: 0.3rem solid {colour} !important; }}'
        for name, colour in EDGES.items()
    )
    st.html(
        f"""<style>
[class*="st-key-edge-"] {{ padding-left: 1rem; }}
{edges}
[class*="st-key-"][class*="tint"] {{ background: rgba(128, 128, 128, 0.07); }}
</style>"""
    )


@cache
def glossary() -> dict[str, str]:
    """Return term -> definition, read from the bullet list in docs/glossary.md."""
    text = (ROOT / "docs" / "glossary.md").read_text(encoding="utf-8")
    return dict(re.findall(r"^- \*\*(.+?):\*\* (.+)$", text, re.MULTILINE))


def define(word: str) -> str:
    """Return the glossary definition of ``word``, which must match a glossary heading."""
    try:
        return glossary()[word]
    except KeyError:
        raise KeyError(
            f"{word!r} is not a heading in docs/glossary.md, so it has no definition. "
            "Use the exact heading text, or add the term to the glossary."
        ) from None


def header(title: str, purpose: str, icon: str, color: str, label: str | None = None) -> None:
    """Show the same header on every page: a colored label, the title, and one line on its use."""
    with st.container(key=f"edge-{color}-header", gap="small"):
        if label:
            st.badge(label, icon=icon, color=color)
        st.title(title, anchor=False)
        st.markdown(purpose)
    st.space("small")


def section_label(section: dict) -> str:
    """Return the number and name shown on a section's label, such as '04 Classification'."""
    return f"{SECTIONS.index(section) + 1:02d} {section['title']}"


def page_header(key: str) -> None:
    """Show the header for one page, in its section's color and icon."""
    page = PAGES[key]
    section = BY_KEY[page["section"]]
    header(
        page["title"], page["purpose"], section["icon"], section["color"], section_label(section)
    )


def heading(text: str) -> None:
    """Show a guide-block heading with its icon."""
    st.subheader(text, icon=ICONS[text], anchor=False)


def opening(key: str) -> None:
    """Show the header, what the page shows and why it matters, then the steps to try."""
    page = PAGES[key]
    page_header(key)
    with st.container(border=True, key="tint-guide"):
        left, right = st.columns(2, gap="medium")
        with left:
            heading(OPENING[0])
            st.markdown(page["what"])
        with right:
            heading(OPENING[1])
            st.markdown(page["why"])
    with st.container(border=True, key="edge-primary-try"):
        heading(OPENING[2])
        st.markdown("\n".join(f"{i}. {step}" for i, step in enumerate(page["try"], start=1)))
    st.space("small")


def look_for(key: str) -> None:
    """Show what to look for, placed directly under the result it describes."""
    with st.container(border=True, key="edge-primary-look"):
        heading(OPENING[3])
        st.markdown(PAGES[key]["look_for"])


def closing(key: str) -> None:
    """Show plain definitions of the terms used, and how to start from the matching template."""
    page = PAGES[key]
    st.space("medium")
    with st.container(border=True, key="tint-closing"):
        heading(CLOSING[0])
        with st.expander("Show the definitions"):
            st.markdown("\n".join(f"* **{word}:** {define(word)}" for word in page["words"]))
        heading(CLOSING[1])
        folder = page["template"].split("/")[-1].replace("_", "-")
        st.markdown(
            f"Start from the `{page['template']}` template. Run this in the project folder. "
            "Then edit the `CONFIG` cell at the top of the copied notebook."
        )
        st.code(f"uv run dskit new {page['template']} my-{folder}", language="bash")


def explain_opening(key: str) -> None:
    """Show the guide block of an explanation panel: what it shows, why, and what to try."""
    block = EXPLAIN[key]
    left, right = st.columns(2, gap="medium")
    left.markdown(f"**{ICONS[OPENING[0]]} {OPENING[0]}**\n\n{block['what']}")
    right.markdown(f"**{ICONS[OPENING[1]]} {OPENING[1]}**\n\n{block['why']}")
    steps = "\n".join(f"{i}. {step}" for i, step in enumerate(block["try"], start=1))
    st.markdown(f"**{ICONS[OPENING[2]]} {OPENING[2]}**\n\n{steps}")


def explain_look_for(key: str) -> None:
    """Show what to look for in an explanation panel, under its charts."""
    st.markdown(f"**{ICONS[OPENING[3]]} {OPENING[3]}**\n\n{EXPLAIN[key]['look_for']}")


@contextmanager
def panel(label: str, icon: str):
    """Open a bordered panel with a small label, for one part of the working area."""
    with st.container(border=True):
        st.markdown(f"**{icon} {label}**")
        yield


def controls():
    """Open the panel that holds a page's controls."""
    return panel("Your choices", ":material/tune:")


def results(label: str = "Results"):
    """Open the panel that holds what the page found."""
    return panel(label, ":material/insights:")


def data_note(text: str) -> None:
    """Say which data the page is using, under its controls."""
    st.caption(f":material/database: {text}")


def tile(label: str, value: str, line: str, **metric) -> None:
    """Show a key number as a bordered tile, with its plain-language line underneath."""
    st.metric(label, value, border=True, **metric)
    st.caption(line)
