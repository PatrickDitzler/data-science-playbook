"""The app's entry point: the shared look, the grouped sidebar, and the home page.

Streamlit runs this file first for every page. It sets the style, then opens the page
the reader picked from the sidebar.
"""

import streamlit as st
from content import GOALS, INTRO, NAVIGATION, PAGES, REPO_URL, SECTIONS
from guide import BY_KEY, apply_style, header, section_label

from dskit import catalog

st.set_page_config(
    page_title="Data Science Playbook", page_icon=":material/insights:", layout="wide"
)
apply_style()


def link(target: dict, label: str, key: str, main: bool = True) -> None:
    """Show a button to an app page or to a worked example on GitHub. Extras are small links."""
    if "page" in target:
        if main:
            if st.button(label, icon=":material/arrow_forward:", key=key):
                st.switch_page(target["page"])
        else:
            st.page_link(target["page"], label=label, icon=":material/arrow_forward:")
    elif main:
        st.link_button(label, target["url"], icon=":material/open_in_new:")
    else:
        st.markdown(f":material/open_in_new: [{label}]({target['url']})")


def section_link(section: dict, key: str) -> None:
    """Show one button for the section, then any extra pages or examples as small links."""
    link(section, section.get("page_label", "Read the worked example"), key)
    for number, extra in enumerate(section.get("more", [])):
        link(extra, extra["label"], f"{key}-{number}", main=False)


def card(number: int, section: dict) -> None:
    """Show one section as a card: its question, when to use it, and its links."""
    color = section["color"]
    with st.container(border=True, key=f"edge-{color}-card-{number}", height="stretch"):
        st.badge(section["family"], icon=section["icon"], color=color)
        st.markdown(f"#### :{color}[{section['icon']}] {number:02d}. {section['title']}")
        st.markdown(
            f"**The question:** {section['question']}\n\n"
            f"**When you would use it:** {section['situation']}\n\n"
            f"**After this you can:** {section['after']}"
        )
        section_link(section, f"card-{number}")


def finder() -> None:
    """Show matching notebooks and a ready-to-copy command for the selected template."""
    query = st.text_input(
        "Search templates and worked examples",
        placeholder="Try survey, forecast, or movie reviews",
        icon=":material/search:",
    )
    if not query.strip():
        return
    matches = catalog.search(query)
    if not matches:
        st.info("No matches. Try fewer words or browse the sections below.")
        return
    choice = st.selectbox(
        f"Choose from {len(matches)} matches" if len(matches) > 1 else "One match",
        options=matches,
        format_func=lambda item: f"{item.kind} | {item.title}",
    )
    if choice.kind == "Worked example":
        st.markdown(f"[Read the worked example on GitHub]({REPO_URL}/blob/HEAD/{choice.path})")
    else:
        st.markdown(
            f"[Preview the notebook on GitHub]({REPO_URL}/blob/HEAD/{choice.path}) "
            "or run this command in the playbook folder to make your own copy."
        )
        st.code(choice.command, language="bash")
        st.caption("Fill in the decision brief with the decision owner before opening the data.")


def home() -> None:
    header("Data Science Playbook", INTRO, ":material/insights:", "primary")

    with st.container(border=True, key="edge-primary-chooser-tint"):
        st.subheader("What do you want to do?", icon=":material/explore:", anchor=False)
        goal = st.selectbox(
            "Choose a goal",
            options=list(GOALS),
            index=None,
            placeholder="Pick the goal closest to yours",
            help="Pick a goal and the app points you to the section that answers it.",
        )
        if goal:
            key, why, target = GOALS[goal]
            section = BY_KEY[key]
            st.success(f"Go to **{section_label(section)}**. {why}", icon=section["icon"])
            if target:
                link(target, target["label"], "goal")
            else:
                section_link(section, "goal")
        finder()

    st.space("medium")
    st.subheader("Every section", icon=":material/grid_view:", anchor=False)
    st.markdown(
        "Each card says what question the section answers and what you can do after it. "
        "Sections in the same family share a color."
    )
    for start in range(0, len(SECTIONS), 2):
        for column, section in zip(st.columns(2), SECTIONS[start : start + 2], strict=False):
            with column:
                card(SECTIONS.index(section) + 1, section)


def page_entry(entry: dict) -> st.Page:
    """Return the sidebar entry for one page. A section's page uses that section's icon."""
    if entry.get("home"):
        return st.Page(home, title=entry["title"], icon=entry["icon"], default=True)
    if "key" in entry:
        page = PAGES[entry["key"]]
        icon = BY_KEY[page["section"]]["icon"]
        return st.Page(entry["page"], title=page["title"], icon=icon)
    return st.Page(entry["page"], title=entry["title"], icon=entry["icon"])


st.navigation(
    {group: [page_entry(entry) for entry in entries] for group, entries in NAVIGATION.items()}
).run()
