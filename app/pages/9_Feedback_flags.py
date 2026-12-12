"""Browse invented feedback tagged against a discovered taxonomy, and flag wrong tags.

An experiment on invented data: it reads and writes one SQLite store, built once from a
small generated world, and nothing else.
"""

import pandas as pd
import streamlit as st
from guide import controls, data_note, header, panel, results

from dskit import settings
from dskit.feedback import browse, flags, store

FOLDER = settings.OUTPUT_DIR / "feedback_flags_app"
NEW = "None of these: propose a new node"

header(
    "Feedback flags",
    "Browse feedback tagged against a taxonomy found in its own text, and flag a wrong tag.",
    ":material/flag:",
    "violet",
    label="Experiment",
)
st.warning(
    "This is an experiment on invented data, and a work in progress that may change "
    "without notice. The feedback, the tools it came from, and "
    "the customers are all made up. The taxonomy was found by clustering the text, with no "
    "labels, so many of its tags are wrong. That is what the flags are for.",
    icon=":material/science:",
)


@st.cache_resource(show_spinner="Building a small invented world, once...")
def world() -> str:
    """Return the store's path, building it the first time."""
    return str(browse.small_world(FOLDER, n_items=300, seed=settings.SEED))


path = world()
version = browse.latest_version(path)
nodes = browse.nodes(path, version)
items = browse.items(path, version)
if items.empty:
    st.info(f"Taxonomy version {version} has no tagged items yet.")
    st.stop()
if "flag_note" in st.session_state:
    st.success(st.session_state.pop("flag_note"))
fine = nodes[nodes["level"] == "subcategory"]
label = {node: f"{row['name']} ({node})" for node, row in nodes.iterrows()}

with controls():
    left, right = st.columns(2)
    sources = left.multiselect("Sources", sorted(items["source_tool"].unique()))
    shown = ["Every node", *sorted(set(items["node"].dropna()), key=lambda n: label.get(n, n))]
    node = right.selectbox("Node", shown, format_func=lambda n: label.get(n, n))
    data_note(f"Taxonomy version {version}: {len(nodes)} nodes, {len(items):,} items.")

chosen = items
if sources:
    chosen = chosen[chosen["source_tool"].isin(sources)]
if node != "Every node":
    chosen = chosen[chosen["node"] == node]

with results("Tagged items"):
    st.dataframe(
        chosen[["source_tool", "name", "corrected", "created_at"]].rename(
            columns={"source_tool": "source", "name": "tag", "corrected": "flagged"}
        ),
        width="stretch",
        height=260,
    )
    item = st.selectbox("Item to read", list(chosen.index)) if len(chosen) else None
    if item is None:
        st.markdown("No items match these choices.")
    else:
        row = chosen.loc[item]
        st.markdown(f"**Tag:** {row['name']} &nbsp; **Source:** {row['source_tool']}")
        if isinstance(row["link"], str) and row["link"]:
            st.markdown(f"**Link:** `{row['link']}` (invented, so it leads nowhere)")
        st.text(row["text"] or "Cleaning left no text for this item.")

with panel("Flag this tag as wrong", ":material/flag:"):
    with st.form("flag"):
        options = [NEW, *fine.index]
        right_node = st.selectbox(
            "The right node, if you know it",
            options,
            format_func=lambda n: n if n == NEW else label[n],
            key="right_node",
        )
        new_name = st.text_input("Name for a new node, if none fits")
        who = st.text_input(
            "Nickname", value="someone", help="Other users of this app can see saved flags."
        )
        sent = st.form_submit_button("Flag")
    if sent and item is not None:
        correct = None if right_node == NEW else right_node
        disputed = row["node"] if row["node"] in fine.index else None
        flag_id = flags.flag(path, item, version, disputed, correct, new_name.strip() or None,
                             who=who.strip() or "someone")  # fmt: skip
        passages = store.query(path, "SELECT id, document_id, text FROM passages "
                               "WHERE channel = 'rules'").to_dict("records")  # fmt: skip
        queued = flags.queue_similar(path, flag_id, item, *flags.item_vectors(passages), k=10)
        flags.propose(path, version, min_flags=3)
        st.session_state["flag_note"] = (
            f"Flag {flag_id} saved for {item}"
            + (", and its correction now wins for that item" if correct else "")
            + f". {len(queued)} similar items are queued to be tagged again."
        )
        st.rerun()

with panel("Pending proposals", ":material/call_split:"):
    pending = store.query(path, "SELECT id, kind, nodes, reason, created_at FROM proposals "
                          "WHERE status = 'pending' AND taxonomy_version = ? ORDER BY id",
                          (version,))  # fmt: skip
    if pending.empty:
        st.markdown("No proposals yet. Three flags on one node propose a split or a merge.")
    else:
        st.dataframe(pending.set_index("id"), width="stretch")
    queue = flags.pending(path)
    st.caption(
        f"{len(flags.read(path))} flags so far; {len(queue)} items wait to be tagged again. "
        "A proposal, once applied, makes a new taxonomy version; nothing changes in place."
    )
    recent = flags.read(path).tail(5)
    if not recent.empty:
        st.dataframe(
            pd.DataFrame(recent)[
                ["item_id", "disputed_node", "correct_node", "new_node_name", "who", "created_at"]
            ],
            width="stretch",
        )
