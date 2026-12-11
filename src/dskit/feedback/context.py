"""Serve what the store knows in a small, bounded form: summary tables and a context pack.

Part of the feedback context experiment, a work in progress: the filters, the parser,
and the pack's layout may change without notice, and every result comes from invented
data.

:func:`load` reads one tagging run and its taxonomy from the store, with the items'
structured fields, the cleaned passages, and the signal marks. Both the run and the
taxonomy are arguments, so a better taxonomy can be swapped in later.

* :func:`summarize` returns small tables for a set of :class:`Filters`: counts by node,
  their change between two periods, counts by source type and customer segment, and
  help desk measures from the tickets' own fields.
* :func:`context_pack` returns one text block that fits a token budget: what was asked
  and how it was read, the top nodes with counts and trend, and a few cleaned passages
  for each, with source, date, and link. It always says how many items matched and how
  many it leaves out.
* :func:`parse` turns a plain question into filters with a few readable phrase rules,
  and TF-IDF over node names, definitions, and passages for the topic. It reports the
  words it could not use. It is passed to :func:`context_pack` as ``reader``, which is
  the place for a chat model to do this step later.
* :func:`recent_pack` is the baseline: the most recent passages, cut to the same budget.

No embeddings, vector database, or language model are used.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from dataclasses import dataclass, field, fields, replace
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from dskit.feedback import clean, signal, store, tag
from dskit.nlp import themes

LEVELS = tag.LEVELS
#: a ticket is slow when its time to resolve is in the slowest quarter of solved tickets
SLOW_QUANTILE = 0.75


@dataclass
class Data:
    """What :func:`load` reads: items with their tags, passages, releases, and nodes."""

    items: pd.DataFrame
    passages: pd.DataFrame
    releases: pd.DataFrame
    taxonomy: tag.Taxonomy
    run_id: int

    @property
    def end(self) -> pd.Timestamp:
        """Return the day after the newest item: the end of the data."""
        return self.items["created_at"].max().normalize() + timedelta(days=1)


def load(
    store_path: str | Path,
    run_id: int,
    taxonomy: tag.Taxonomy,
    cleaning_channel: str = "rules",
    marker: str = signal.RULES_NAME,
) -> Data:
    """Read the item tags of ``run_id`` and everything a pack needs from the store."""
    store.upgrade(store_path)
    documents = store.query(store_path, "SELECT id, source_type, origin_channel, customer, "
                            "link, created_at, fields FROM documents")  # fmt: skip
    extra = pd.DataFrame([json.loads(f) for f in documents.pop("fields")])
    for column in ("customer_segment", "customer_plan", "time_to_resolve_hours", "touches",
                   "status"):  # fmt: skip
        documents[column] = extra.get(column, None)
    documents["created_at"] = pd.to_datetime(documents["created_at"], utc=True).dt.tz_convert(None)
    tags = store.read_tags(store_path, run_id, "item")
    paths = (
        tags.groupby("target_id")
        .apply(
            lambda rows: [
                tuple(v for v in row[list(LEVELS)] if isinstance(v, str))
                for _, row in rows.sort_values("rank").iterrows()
            ],
            include_groups=False,
        )
        .rename("paths")
    )
    items = documents.rename(columns={"id": "item"}).set_index("item").join(paths, how="inner")
    passages = store.query(
        store_path,
        "SELECT p.id, p.document_id AS item, p.position, p.text, p.tokens, "
        "COALESCE(m.score, 0) AS signal FROM passages p LEFT JOIN signal_marks m "
        "ON m.passage_id = p.id AND m.marker = ? WHERE p.channel = ? "
        "ORDER BY p.document_id, p.position",
        (marker, cleaning_channel),
    )
    passages = passages[passages["item"].isin(items.index)].reset_index(drop=True)
    releases = store.query(store_path, "SELECT version, released_on FROM releases "
                           "ORDER BY released_on")  # fmt: skip
    releases["released_on"] = pd.to_datetime(releases["released_on"])
    return Data(items, passages, releases, taxonomy, run_id)


@dataclass
class Filters:
    """Which items to look at. Every field left empty means no limit."""

    start: str | None = None  # first day, ISO date
    end: str | None = None  # the day after the last day
    source_types: tuple[str, ...] = ()
    origin_channels: tuple[str, ...] = ()
    segments: tuple[str, ...] = ()
    plans: tuple[str, ...] = ()
    nodes: tuple[str, ...] = ()  # node names at any level
    kind: str | None = None  # "problem" or "request", read by the cue rules
    slow: bool = False  # tickets in the slowest quarter by time to resolve
    min_touches: int | None = None

    def describe(self) -> list[str]:
        """Return one plain line per filter in use."""
        names = {
            "start": "created on or after", "end": "created before",
            "source_types": "source type", "origin_channels": "origin channel",
            "segments": "customer segment", "plans": "customer plan", "nodes": "topic",
            "kind": "kind", "min_touches": "at least this many touches",
        }  # fmt: skip
        lines = []
        for item in fields(self):
            value = getattr(self, item.name)
            if item.name == "slow" and value:
                lines.append("tickets in the slowest quarter by time to resolve")
            elif value and item.name != "slow":
                shown = ", ".join(value) if isinstance(value, tuple) else value
                lines.append(f"{names[item.name]}: {shown}")
        return lines or ["no filters: every item"]


def _cue(kind: str) -> re.Pattern:
    return signal.CUES[kind]


def apply(data: Data, filters: Filters) -> pd.DataFrame:
    """Return the items that pass ``filters``."""
    items = data.items
    keep = pd.Series(True, index=items.index)
    if filters.start:
        keep &= items["created_at"] >= pd.Timestamp(filters.start)
    if filters.end:
        keep &= items["created_at"] < pd.Timestamp(filters.end)
    for column, chosen in (("source_type", filters.source_types),
                           ("origin_channel", filters.origin_channels),
                           ("customer_segment", filters.segments),
                           ("customer_plan", filters.plans)):  # fmt: skip
        if chosen:
            keep &= items[column].isin(chosen)
    if filters.nodes:
        wanted = set(filters.nodes)
        keep &= items["paths"].map(lambda paths: any(wanted & set(path) for path in paths))
    if filters.slow:
        hours = pd.to_numeric(items["time_to_resolve_hours"], errors="coerce")
        keep &= hours >= hours.quantile(SLOW_QUANTILE)
    if filters.min_touches:
        keep &= pd.to_numeric(items["touches"], errors="coerce") >= filters.min_touches
    if filters.kind:
        pattern = _cue(filters.kind)
        said = data.passages[data.passages["text"].map(lambda t: bool(pattern.search(t)))]["item"]
        keep &= items.index.isin(set(said))
    return items[keep]


def _at(paths: list[tuple], depth: int) -> set[str]:
    """Return the nodes an item counts under at one depth: each path's node there, or
    its last node when the path stops above that depth."""
    return {path[min(depth, len(path) - 1)] for path in paths if path}


def carrying(items: pd.DataFrame, node: str, level: str = "subcategory") -> pd.DataFrame:
    """Return the items :func:`node_counts` counts under ``node``."""
    depth = LEVELS.index(level)
    return items[items["paths"].map(lambda paths: node in _at(paths, depth))]


def node_counts(items: pd.DataFrame, level: str = "subcategory") -> pd.Series:
    """Return how many items carry each node at ``level``, most first.

    An item counts once per node, across its main and secondary paths. A path that stops
    above ``level`` counts at the level it reaches, so vague items are not lost.
    """
    depth = LEVELS.index(level)
    found = items["paths"].map(lambda paths: _at(paths, depth))
    counts = pd.Series([node for nodes in found for node in nodes], dtype=object).value_counts()
    return counts.drop(tag.OTHER, errors="ignore").rename("items")


def _periods(data: Data, filters: Filters) -> tuple[pd.Timestamp, pd.Timestamp, pd.Timestamp]:
    """Return the start of the earlier period, the split, and the end of the later one."""
    end = pd.Timestamp(filters.end) if filters.end else data.end
    start = pd.Timestamp(filters.start) if filters.start else end - timedelta(days=90)
    return start - (end - start), start, end


def summarize(data: Data, filters: Filters | None = None, level: str = "subcategory") -> dict:
    """Return small tables for the items that pass ``filters``.

    * ``nodes``: items per node at ``level``, their share, and the change from the
      period before (as long as the filtered window, or the 90 days before the last 90).
    * ``sources`` and ``segments``: items by source type and by customer segment.
    * ``help desk``: for support tickets, per node, the median hours to resolve, the
      mean touches, and how many tickets took five or more touches.
    """
    filters = filters or Filters()
    chosen = apply(data, filters)
    before, split, end = _periods(data, filters)
    window = apply(data, replace(filters, start=None, end=None))
    later = node_counts(window[(window["created_at"] >= split) & (window["created_at"] < end)],
                        level)  # fmt: skip
    earlier = node_counts(window[(window["created_at"] >= before) &
                                 (window["created_at"] < split)], level)  # fmt: skip
    counts = node_counts(chosen, level)
    nodes = pd.DataFrame({
        "items": counts,
        "share %": (100 * counts / max(1, len(chosen))).round(1),
        "earlier period": earlier.reindex(counts.index).fillna(0).astype(int),
        "later period": later.reindex(counts.index).fillna(0).astype(int),
    })  # fmt: skip
    nodes["change"] = nodes["later period"] - nodes["earlier period"]
    tickets = chosen[chosen["source_type"] == "support ticket"]
    help_desk = []
    for node in node_counts(tickets, level).index:
        mine = carrying(tickets, node, level)
        hours = pd.to_numeric(mine["time_to_resolve_hours"], errors="coerce")
        touches = pd.to_numeric(mine["touches"], errors="coerce")
        help_desk.append({"node": node, "tickets": len(mine),
                          "median hours to resolve": round(float(hours.median()), 1)
                          if hours.notna().any() else None,
                          "mean touches": round(float(touches.mean()), 1),
                          "5 or more touches": int((touches >= 5).sum())})  # fmt: skip
    return {
        "nodes": nodes,
        "sources": chosen["source_type"].value_counts().rename("items").to_frame(),
        "segments": chosen["customer_segment"]
        .fillna("unknown")
        .value_counts()
        .rename("items")
        .to_frame(),
        "help desk": pd.DataFrame(help_desk).set_index("node") if help_desk else pd.DataFrame(),
    }


# ---- from a question to filters --------------------------------------------------------

SOURCE_PHRASES = {
    r"support tickets?|help ?desk|tickets?|(does|by|from|the) support|support (team|handles?)": "support ticket",
    r"(sales )?demo calls?|sales (calls?|demos?)|demos?": "sales call",
    r"(customer )?interviews?": "customer interview",
    r"surveys?( answers?| responses?)?": "survey answer",
    r"feedback board|board posts?|idea board": "feature request",
    r"internal chat|team chat|internal messages?|chat channel": "internal message",
}
CHANNEL_PHRASES = {r"by phone|phone": "phone", r"by email|over email|email tickets?": "email",
                   r"(live|web) chat": "chat"}  # fmt: skip
SEGMENT_PHRASES = {r"enterprise (customers|accounts|clients|users|teams|companies)": "enterprise",
                   r"small business(es)?": "small business", r"mid-?market": "mid-market"}  # fmt: skip
PLAN_PHRASES = {rf"{plan} plan": plan for plan in ("free", "team", "business", "enterprise")}
KIND_PHRASES = {
    r"pain points?|problems?|complaints?|complain\w*|bugs?|broken|frustrat\w*": "problem",
    r"(feature )?requests?|ask(ed|s|ing)? for|wish(es)?|want(s|ed)?|ideas?": "request",
}
SLOW_PHRASES = r"slow(est)? to (resolve|solve|close)|take (the )?longest|slow(est)? tickets?"
FILLER = {
    "a",
    "about",
    "all",
    "an",
    "and",
    "any",
    "are",
    "as",
    "at",
    "be",
    "been",
    "by",
    "can",
    "come",
    "comes",
    "came",
    "could",
    "do",
    "does",
    "did",
    "for",
    "from",
    "get",
    "has",
    "have",
    "how",
    "i",
    "in",
    "is",
    "it",
    "its",
    "main",
    "me",
    "most",
    "mention",
    "mentions",
    "of",
    "on",
    "or",
    "our",
    "people",
    "say",
    "says",
    "said",
    "show",
    "tell",
    "that",
    "the",
    "their",
    "them",
    "there",
    "these",
    "they",
    "this",
    "those",
    "to",
    "top",
    "up",
    "us",
    "we",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
    "would",
    "frequent",
    "frequently",
    "common",
    "current",
    "currently",
    "biggest",
    "customers",
    "customer",
    "users",
    "user",
    "often",
    "issues",
    "issue",
    "things",
    "topics",
    "feedback",
    "handle",
    "handles",
    "repeatedly",
    "again",
    "keep",
    "keeps",
    "think",
    "talk",
}


def _dates(text: str, data: Data, filters: Filters, read: list[str]) -> tuple[str, Filters]:
    """Read release and recent-time phrases; return the rest of the text and the filters."""
    releases = data.releases
    found = re.search(r"since the (last|latest) release|since (the )?last update", text)
    before_end = releases[releases["released_on"] < data.end]
    if found and len(before_end):
        last = before_end.iloc[-1]
        filters = replace(filters, start=last["released_on"].date().isoformat())
        read.append(f"since the last release, {last['version']} on "
                    f"{last['released_on'].date().isoformat()}")  # fmt: skip
        text = text.replace(found.group(0), " ")
    found = re.search(r"(after|since) (release |version )?(\d+\.\d+)", text)
    if found and found.group(3) in set(releases["version"]):
        rows = releases.reset_index(drop=True)
        at = int(rows.index[rows["version"] == found.group(3)][0])
        start = rows.at[at, "released_on"].date().isoformat()
        end = rows.at[at + 1, "released_on"].date().isoformat() if at + 1 < len(rows) else None
        filters = replace(filters, start=start, end=end)
        read.append(f"after release {found.group(3)}, from {start}"
                    + (f" until the next release on {end}" if end else ""))  # fmt: skip
        text = text.replace(found.group(0), " ")
    words = {"week": 7, "month": 30, "quarter": 91, "year": 365}
    numbers = {"two": 2, "three": 3, "four": 4, "six": 6}
    found = re.search(r"(in )?the (last|past) (\d+|two|three|four|six)? ?(week|month|quarter|"
                      r"year)s?", text)  # fmt: skip
    if found:
        many = found.group(3)
        count = int(numbers.get(many, many)) if many else 1
        days = count * words[found.group(4)]
        start = (data.end - timedelta(days=days)).date().isoformat()
        filters = replace(filters, start=start)
        read.append(f"the last {days} days, from {start}")
        text = text.replace(found.group(0), " ")
    return text, filters


def _phrases(text: str, table: dict, read: list[str], label: str) -> tuple[str, list[str]]:
    chosen = []
    for pattern, value in table.items():
        found = re.search(rf"\b({pattern})\b", text)
        if found and value not in chosen:
            chosen.append(value)
            read.append(f"{label}: {value} (from {found.group(0)!r})")
            text = text[: found.start()] + " " + text[found.end() :]
    return text, chosen


def topic_index(data: Data, per_node: int = 40) -> tuple[TfidfVectorizer, object, list[str]]:
    """Return a TF-IDF index of every node: its name, definition, parents, and passages."""
    table = data.taxonomy.table
    docs, names = [], []
    by_node: dict[str, list[str]] = {}
    texts = data.passages.groupby("item")["text"].agg(" ".join)
    for item, paths in data.items["paths"].items():
        for path in paths[:1]:
            for node in path:
                if len(by_node.setdefault(node, [])) < per_node and item in texts.index:
                    by_node[node].append(texts[item])
    for row in table.itertuples(index=False):
        node = row.subcategory or row.category or row.theme
        if node == tag.OTHER or not isinstance(node, str) or node in names:
            continue
        parents = " ".join(v for v in (row.theme, row.category) if isinstance(v, str))
        name_words = f"{node} {node} {node} {parents}"  # the name counts most
        docs.append(f"{name_words} {row.definition} " + " ".join(by_node.get(node, [])))
        names.append(node)
    vectorizer = TfidfVectorizer(stop_words="english", sublinear_tf=True)
    return vectorizer, vectorizer.fit_transform(docs), names


@dataclass
class Reading:
    """How a question was read: its filters, what each part meant, and what was ignored."""

    question: str
    filters: Filters
    read: list[str] = field(default_factory=list)
    ignored: list[str] = field(default_factory=list)


def _singular(word: str) -> str:
    return word[:-1] if word.endswith("s") and not word.endswith("ss") and len(word) > 3 else word


def _by_name(words: list[str], taxonomy: tag.Taxonomy) -> tuple[str, list[str]] | None:
    """Return the node whose name the words cover best, and the words used, or None.

    A node is chosen when the words cover at least half of its name. Ties go to the
    higher level, so "dashboards" picks the category Dashboards, not "dashboard sharing".
    """
    said = {_singular(part): w for w in words for part in re.split(r"[-']", w) if part}
    best, best_score = None, 0.0
    for depth, level in enumerate(LEVELS):
        for name in taxonomy.table[level].dropna().unique():
            if not name or name == tag.OTHER:
                continue
            parts = {_singular(w) for w in re.findall(r"[a-z]+", name.lower())} - {"and", "to"}
            covered = parts & set(said)
            score = len(covered) / len(parts) if parts else 0
            if score >= 0.5 and score > best_score:
                best, best_score, used = name, score, [said[w] for w in covered]
    return (best, used) if best else None


def parse(question: str, data: Data, index=None, min_similarity: float = 0.15) -> Reading:
    """Turn a plain question into filters with readable phrase rules; no chat model.

    Dates come from phrases such as "since the last release", "after 4.3", or "in the
    last three months"; sources, channels, segments, plans, a kind (problems or
    requests), and slow tickets from fixed phrases. The words left over pick a topic:
    a node whose name they cover, or else the node whose name, definition, and passages
    are most like them by TF-IDF, if any is close enough. Words that pick nothing are reported as ignored.
    """
    text = " " + question.lower().replace("?", " ").replace(",", " ") + " "
    read: list[str] = []
    text, filters = _dates(text, data, Filters(), read)
    if re.search(SLOW_PHRASES, text):
        filters = replace(filters, slow=True, source_types=("support ticket",))
        read.append("slow: tickets in the slowest quarter by time to resolve")
        text = re.sub(SLOW_PHRASES, " ", text)
    text, plans = _phrases(text, PLAN_PHRASES, read, "customer plan")
    text, segments = _phrases(text, SEGMENT_PHRASES, read, "customer segment")
    text, channels = _phrases(text, CHANNEL_PHRASES, read, "origin channel")
    text, sources = _phrases(text, SOURCE_PHRASES, read, "source type")
    text, kinds = _phrases(text, KIND_PHRASES, read, "kind")
    filters = replace(
        filters,
        plans=tuple(plans), segments=tuple(segments), origin_channels=tuple(channels),
        source_types=tuple(dict.fromkeys(filters.source_types + tuple(sources))),
        kind=kinds[0] if len(kinds) == 1 else None,
    )  # fmt: skip
    if len(kinds) > 1:
        read.append("both problems and requests, so no kind filter")
    words = [w for w in re.findall(r"[a-z][a-z'-]+", text) if w not in FILLER and len(w) > 2]
    ignored = []
    named = _by_name(words, data.taxonomy) if words else None
    if named:
        node, used = named
        filters = replace(filters, nodes=(node,))
        read.append(f"topic: {node} (its name matches {' '.join(used)!r})")
        ignored = [w for w in words if w not in used]
    elif words:
        vectorizer, matrix, names = index or topic_index(data)
        query = vectorizer.transform([" ".join(words)])
        known = [w for w in words if w in vectorizer.vocabulary_]
        similarity = cosine_similarity(query, matrix).ravel() if known else np.zeros(1)
        best = int(similarity.argmax())
        if known and similarity[best] >= min_similarity:
            filters = replace(filters, nodes=(names[best],))
            read.append(f"topic: {names[best]} (from {' '.join(known)!r}, "
                        f"similarity {similarity[best]:.2f})")  # fmt: skip
            ignored = [w for w in words if w not in known]
        else:
            ignored = words
    return Reading(question, filters, read, ignored)


# ---- the pack ------------------------------------------------------------------------------


@dataclass
class Pack:
    """One context pack: its text, its size, and what it covers and leaves out."""

    text: str
    tokens: int
    budget: int
    nodes: list[str]  # the nodes listed, in order
    matched: int  # items that pass the filters
    reading: Reading | None = None
    passages: int = 0


def _similar(a: str, b: str) -> bool:
    """Return True for near duplicates: two passages sharing most of their words."""
    first, second = set(a.lower().split()), set(b.lower().split())
    return len(first & second) / max(1, len(first | second)) >= 0.6


def _pick(candidates: pd.DataFrame, chosen_texts: list[str], n: int) -> list:
    """Return up to ``n`` passages: signal first, no near duplicates, spread across
    sources and customers in turn."""
    order = candidates.sort_values(["signal", "created_at"], ascending=[False, False])
    groups: dict[tuple, list] = {}
    for row in order.itertuples(index=False):
        groups.setdefault((row.source_type, row.customer), []).append(row)
    picked: list = []
    while len(picked) < n and any(groups.values()):
        for key in list(groups):
            if not groups[key]:
                continue
            row = groups[key].pop(0)
            if any(_similar(row.text, text) for text in chosen_texts):
                continue
            picked.append(row)
            chosen_texts.append(row.text)
            groups.pop(key) if not groups[key] else None
            if len(picked) == n:
                break
    return picked


def _quote(row, max_chars: int = 220) -> str:
    text = " ".join(themes.mask_contact_details(row.text).split())
    text = text if len(text) <= max_chars else text[: max_chars - 3].rstrip() + "..."
    return (f'   - [{row.source_type}, {row.created_at.date().isoformat()}] "{text}" '
            f"{row.link}")  # fmt: skip


def context_pack(
    data: Data,
    question: str | Filters,
    token_budget: int = 600,
    level: str = "subcategory",
    top: int = 5,
    quotes: int = 2,
    reader: Callable[[str, Data], Reading] = parse,
) -> Pack:
    """Return one text block, within ``token_budget`` rough tokens, for a question or filters.

    It states the question, how it was read and what was ignored, the filters, how many
    items matched, and what the pack leaves out; then the top nodes with counts and
    trend, each with a few cleaned passages. ``reader`` turns a question into filters:
    :func:`parse` by default, or anything with its signature, such as a chat model.
    """
    reading = reader(question, data) if isinstance(question, str) else Reading("", question)
    filters = reading.filters
    chosen = apply(data, filters)
    counts = node_counts(chosen, level)
    _, split, _ = _periods(data, filters)
    halfway = chosen["created_at"].min() + (chosen["created_at"].max()
                                            - chosen["created_at"].min()) / 2 if len(chosen) else split  # fmt: skip
    head = []
    if reading.question:
        head.append(f"Question: {reading.question}")
        head.append("Read as: " + ("; ".join(reading.read) or "nothing in it was recognized"))
        head.append("Ignored: " + (", ".join(repr(w) for w in reading.ignored) or "nothing"))
    head.append("Filters: " + "; ".join(filters.describe()))
    if clean.tokens("\n".join(head)) + 60 > token_budget:  # a long question: keep the filters
        head = head[-1:]
    passages = data.passages.merge(chosen[["source_type", "customer", "created_at", "link",
                                           "paths"]], left_on="item", right_index=True)  # fmt: skip
    if filters.kind:
        cue = _cue(filters.kind)
        passages = passages.assign(signal=passages["signal"] + passages["text"].map(
            lambda t: float(bool(cue.search(t)))))  # fmt: skip
    body, listed, shown_items, used = [], [], set(), []
    footer_room = 60
    for rank, (node, count) in enumerate(counts.head(top).items(), 1):
        mine = carrying(chosen, node, level)
        early = int((mine["created_at"] < halfway).sum())
        late = len(mine) - early
        noun = "item" if count == 1 else "items"
        line = (f"{rank}. {node}: {count} {noun}, {100 * count / len(chosen):.0f}% of matched; "
                f"{early} in the first half of the period, {late} in the second")  # fmt: skip
        candidates = passages[passages["item"].isin(mine.index)]
        picked = _pick(candidates, used, quotes)
        block = [line, *(_quote(row) for row in picked)]
        trial = "\n".join(head + ["", *body, *block])
        if clean.tokens(trial) + footer_room > token_budget:
            if clean.tokens("\n".join(head + ["", *body, line])) + footer_room <= token_budget:
                body.append(line)
                listed.append(node)
            break
        body += block
        listed.append(node)
        shown_items.update(row.item for row in picked)
    quoted = sum(line.startswith("   - ") for line in body)
    footer = (f"Matched {len(chosen):,} items with {len(counts):,} nodes. This pack lists "
              f"{len(listed)} nodes and quotes {quoted} passages from {len(shown_items)} "
              f"items; {len(counts) - len(listed):,} nodes and "
              f"{len(chosen) - len(shown_items):,} items are left out of it.")  # fmt: skip
    if not len(chosen):
        footer = "No items match these filters, so the pack has nothing to show."
    text = "\n".join([*head, footer, "", *body])
    return Pack(text, clean.tokens(text), token_budget, listed, len(chosen), reading, quoted)


def recent_pack(
    data: Data, token_budget: int = 600, level: str = "subcategory", top: int = 5
) -> Pack:
    """The baseline: the most recent passages, newest first, cut to ``token_budget``.

    Its nodes are those of the quoted items, by how many quoted items carry them.
    """
    newest = data.passages.merge(data.items[["source_type", "created_at", "link"]],
                                 left_on="item", right_index=True)  # fmt: skip
    newest = newest.sort_values(["created_at", "position"], ascending=[False, True])
    lines, items = ["The most recent passages:"], []
    for row in newest.itertuples(index=False):
        line = _quote(row)
        if clean.tokens("\n".join([*lines, line])) > token_budget:
            break
        lines.append(line)
        items.append(row.item)
    nodes = node_counts(data.items.loc[list(dict.fromkeys(items))], level)
    text = "\n".join(lines)
    return Pack(text, clean.tokens(text), token_budget, list(nodes.head(top).index),
                len(data.items), None, len(lines) - 1)  # fmt: skip


def costs(data: Data, store_path: str | Path, items) -> dict[str, int]:
    """Return rough tokens to hand over ``items`` as raw documents and as cleaned passages."""
    items = set(items)
    raw = store.query(store_path, "SELECT document_id, raw_text FROM segments")
    raw = raw[raw["document_id"].isin(items)]
    cleaned = data.passages[data.passages["item"].isin(items)]
    return {"raw documents": int(sum(clean.tokens(t) for t in raw["raw_text"])),
            "cleaned passages": int(cleaned["tokens"].sum())}  # fmt: skip
