"""Clean each document's segments and split them into passages.

Part of the feedback context experiment, a work in progress: the rules, the passage
shape, and the names here may change without notice.

The rules were written by reading the invented exports, the way a person would read a
real tool's exports before cleaning them. They fit these invented formats; real exports
need their own. Each rule is a small function from text to text, and :data:`RULES`
picks the rules for each source type, so a new source can reuse some and replace others.

Cleaning never deletes a document and never changes the stored raw text. A near
duplicate is kept and points at the first document it repeats. Nothing here reads the
truth folder: the rules see only the documents and segments the readers returned.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable

from dskit.nlp.themes import mask_contact_details

VERSION = "1"
#: the cleaning channels: every rule, or the rules that read a message's layout only
CHANNELS = {"rules": True, "layout rules": False}
#: the longest passage, in rough tokens, that every tagging channel can take
MAX_TOKENS = 128

_QUOTE_HEAD = re.compile(r"^On \d{4}-\d{2}-\d{2},? .{0,80} wrote:\s*$", re.MULTILINE)
_LEGAL = re.compile(
    r"confidential|intended recipient|named recipient|received (it|this) in error|privileged"
    r"|unsubscribe|disclaimer|private information|before printing|sender's permission",
    re.IGNORECASE,
)
_AUTO_REPLY = re.compile(
    r"out of (the )?office|automatic reply|auto-?reply|away from my desk|on leave until"
    r"|limited access to email",
    re.IGNORECASE,
)
_SIGN_OFF = re.compile(
    r"^(thanks|thank you|many thanks|thanks again|cheers|best|best regards|kind regards"
    r"|regards|warm regards|sincerely|all the best|talk soon|thanks for your help)[\w ]{0,20}[,.!]?$",
    re.IGNORECASE,
)
_GREETING_LINE = re.compile(
    r"^(hi|hello|hey|dear|good (morning|afternoon|evening)|greetings)\b[^.?\n]{0,30}[,!:]$"
    r"|^(hi|hello|hey)( there| team| all)?$",
    re.IGNORECASE,
)
_GREETING_WORD = re.compile(r"^(hi|hello|hey there|hey)[,!]?\s+(?=(?-i:[A-Z]))", re.IGNORECASE)
_PLACEHOLDER = re.compile(r"^\W*(n/?a|none|nothing|no comment|-+|\.+)\W*$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[\"'(]?[A-Z0-9+])|\n+")


def sentences(text: str) -> list[str]:
    """Split ``text`` at sentence ends and line breaks."""
    return [piece.strip() for piece in _SENTENCE_END.split(text) if piece.strip()]


def tokens(text: str) -> int:
    """Return a rough token count: about four characters a token."""
    return max(1, round(len(text) / 4)) if text else 0


def _key(sentence: str) -> str:
    return " ".join(sentence.lower().split())


# ---- rules: each takes text and returns cleaned text ------------------------------------


def drop_auto_reply(text: str) -> str:
    """Drop a whole message that says the sender is away."""
    return "" if _AUTO_REPLY.search(text) else text


def drop_quoted_reply(text: str) -> str:
    """Drop an ``On <date>, <name> wrote:`` header and everything quoted with ``>``."""
    head = _QUOTE_HEAD.search(text)
    if head:
        text = text[: head.start()]
    return "\n".join(line for line in text.splitlines() if not line.startswith(">")).strip()


def drop_legal_footer(text: str) -> str:
    """Drop paragraphs that read like a legal or confidentiality notice."""
    parts = text.split("\n\n")
    return "\n\n".join(part for part in parts if not _LEGAL.search(part)).strip()


def drop_signature(text: str) -> str:
    """Drop a sign-off line such as ``Thanks,`` and the short lines after it."""
    lines = text.splitlines()
    for index, line in enumerate(lines):
        rest = lines[index + 1 :]
        if _SIGN_OFF.match(line.strip()) and len(rest) <= 5 and all(len(r) < 60 for r in rest):
            return "\n".join(lines[:index]).strip()
        if line.strip().lower().startswith("sent from my"):
            return "\n".join(lines[: max(0, index - 1)]).strip()
    return text


def drop_greeting(text: str) -> str:
    """Drop an opening line such as ``Hi there,`` or a leading ``hello``."""
    first, _, rest = text.partition("\n")
    if _GREETING_LINE.match(first.strip()):
        return rest.strip()
    return _GREETING_WORD.sub("", text, count=1)


def drop_placeholder(text: str) -> str:
    """Drop an answer that only fills the box, such as ``n/a``."""
    return "" if _PLACEHOLDER.match(text) else text


class Boilerplate:
    """Drop sentences that many documents of one source share, such as ``+1``.

    Fitted on the documents being cleaned, not on any labels: a sentence found in at
    least ``share`` of a source's documents, and in at least ``least`` of them, is taken
    as boilerplate for that source. ``shares`` sets a higher bar for a source where
    people repeat each other's words on purpose, such as a feature board. ``keep_first_line`` spares a title, which repeats
    when many people ask for the same thing.
    """

    def __init__(self, share: float = 0.02, least: int = 10, shares: dict | None = None):
        self.share, self.least = share, least
        self.shares = {"feature request": 0.05} if shares is None else shares
        self.common: dict[str, set[str]] = {}

    def fit(self, by_document: dict[str, tuple[str, list[str]]]) -> Boilerplate:
        """Fit on ``{document id: (source type, [texts])}``."""
        seen: dict[str, Counter] = {}
        sizes: Counter = Counter()
        for source, texts in by_document.values():
            sizes[source] += 1
            found = {_key(s) for text in texts for s in sentences(text)}
            seen.setdefault(source, Counter()).update(found)
        for source, counts in seen.items():
            floor = max(self.least, self.shares.get(source, self.share) * sizes[source])
            self.common[source] = {key for key, n in counts.items() if n >= floor}
        return self

    def rule(self, source: str, keep_first_line: bool = False) -> Callable[[str], str]:
        common = self.common.get(source, set())

        def drop_boilerplate(text: str) -> str:
            head, rest = ("", text)
            if keep_first_line:
                head, _, rest = text.partition("\n")
            kept = [s for s in sentences(rest) if _key(s) not in common]
            return "\n".join(part for part in (head, " ".join(kept)) if part).strip()

        return drop_boilerplate


#: per source type: the speaker roles whose turns are dropped, and the text rules in order
RULES: dict[str, dict] = {
    "support ticket": {
        "drop_roles": {"agent"},
        "rules": [drop_auto_reply, drop_quoted_reply, drop_legal_footer, drop_signature,
                  drop_greeting, "boilerplate"],
    },
    "feature request": {"drop_roles": {"staff"}, "rules": ["boilerplate title"]},
    "internal message": {"drop_roles": {"bot"}, "rules": ["boilerplate"]},
    "sales call": {"drop_roles": {"host"}, "rules": ["boilerplate"]},
    "customer interview": {"drop_roles": {"interviewer"}, "rules": ["boilerplate"]},
    "survey answer": {"drop_roles": set(), "rules": [drop_placeholder, "boilerplate"]},
}  # fmt: skip
#: source types whose passages are windows of several speaker turns
WINDOWED = {"sales call", "customer interview"}


def _structural(source: str) -> list[Callable[[str], str]]:
    return [rule for rule in RULES[source]["rules"] if callable(rule)]


def _apply(text: str, steps: list[Callable[[str], str]]) -> tuple[str, list[str]]:
    fired = []
    for rule in steps:
        after = rule(text)
        if after != text:
            fired.append(rule.__name__)
            text = after
        if not text:
            break
    return text, fired


class Cleaner:
    """Clean segments by source type; fit once on the documents to be cleaned."""

    def __init__(
        self, documents: Iterable[dict], segments: Iterable[dict], boilerplate: bool = True
    ):
        self.use_boilerplate = boilerplate
        self.source = {doc["id"]: doc["source_type"] for doc in documents}
        self.segments = list(segments)
        early: dict[str, tuple[str, list[str]]] = {}
        for segment in self.segments:
            source = self.source[segment["document_id"]]
            if segment["speaker_role"] in RULES[source]["drop_roles"]:
                continue
            text, _ = _apply(segment["raw_text"], _structural(source))
            early.setdefault(segment["document_id"], (source, []))[1].append(text)
        self.boilerplate = Boilerplate().fit(early)

    def steps(self, source: str, first: bool = False) -> list[Callable[[str], str]]:
        """Return the rules for one source; ``first`` marks a document's first segment."""
        steps = []
        for rule in RULES[source]["rules"]:
            if callable(rule):
                steps.append(rule)
            elif self.use_boilerplate:
                steps.append(self.boilerplate.rule(source, first and rule.endswith("title")))
        return [*steps, mask_contact_details]

    def clean(self, segment: dict) -> tuple[str, list[str]]:
        """Return a segment's cleaned text and the names of the rules that changed it."""
        source = self.source[segment["document_id"]]
        if segment["speaker_role"] in RULES[source]["drop_roles"]:
            return "", [f"drop {segment['speaker_role']} turn"]
        return _apply(segment["raw_text"], self.steps(source, segment["position"] == 0))


def _chunks(text: str, limit: int) -> list[str]:
    """Split text that is too long into runs of whole sentences under ``limit`` tokens."""
    if tokens(text) <= limit:
        return [text]
    out, run = [], ""
    for sentence in sentences(text):
        joined = f"{run} {sentence}".strip()
        if run and tokens(joined) > limit:
            out.append(run)
            run = sentence
        else:
            run = joined
    return [*out, run] if run else out


def passages(
    documents: list[dict],
    segments: list[dict],
    channel: str = "rules",
    max_tokens: int = MAX_TOKENS,
) -> list:
    """Clean every segment and split each document into passages.

    A ticket, a post, a chat thread, and a survey answer give a passage per kept
    message; a call and an interview give windows of kept turns. Anything still longer
    than ``max_tokens`` is split by sentences. Each passage keeps its document, position,
    the segment positions it came from, speaker role, rough token count, the rules that
    changed it, the document it repeats, if any, and the cleaning channel and version.
    ``channel`` is ``"rules"`` for every rule, or ``"layout rules"`` to skip the rule
    that drops sentences many documents share.
    """
    cleaner = Cleaner(documents, segments, CHANNELS[channel])
    kept: dict[str, list] = {}
    for segment in segments:
        text, fired = cleaner.clean(segment)
        if text:
            kept.setdefault(segment["document_id"], []).append((segment, text, fired))
    duplicates = near_duplicates(documents, kept)
    out = []
    for doc in documents:
        units, windowed = kept.get(doc["id"], []), doc["source_type"] in WINDOWED
        groups: list[list] = []
        for unit in units:
            last = groups[-1] if groups else None
            joined = sum(tokens(u[1]) for u in last) + tokens(unit[1]) if last else 0
            if windowed and last and joined <= max_tokens:
                last.append(unit)
            else:
                groups.append([unit])
        for group in groups:
            roles = {u[0]["speaker_role"] for u in group}
            text = "\n".join(u[1] for u in group)
            fired = sorted({name for u in group for name in u[2]})
            for piece in _chunks(text, max_tokens):
                out.append(
                    {
                        "document_id": doc["id"],
                        "first_segment": group[0][0]["position"],
                        "last_segment": group[-1][0]["position"],
                        "speaker_role": roles.pop() if len(roles) == 1 else "mixed",
                        "text": piece,
                        "tokens": tokens(piece),
                        "rules": fired,
                        "duplicate_of": duplicates.get(doc["id"]),
                        "channel": channel,
                        "channel_version": VERSION,
                    }
                )
    _number(out)
    return out


def _number(found: list[dict]) -> None:
    position: Counter = Counter()
    for passage in found:
        passage["position"] = position[passage["document_id"]]
        passage["id"] = "~".join(
            [passage["document_id"], passage["channel"], passage["channel_version"],
             str(passage["position"])]
        )  # fmt: skip
        position[passage["document_id"]] += 1


def near_duplicates(documents: list[dict], kept: dict[str, list]) -> dict[str, str]:
    """Return ``{document id: id of the earlier document it repeats}``.

    Two documents of the same tool are near duplicates when the opening message of the
    later one repeats at least two longer sentences of the earlier one's, and those make
    up most of what it says. An opening with only one longer sentence is never matched. The first is kept as the original; nothing is deleted.
    """
    found: dict[str, str] = {}
    index: dict[tuple[str, str], list[str]] = {}
    for doc in sorted(documents, key=lambda d: (d["created_at"], d["id"])):
        units = kept.get(doc["id"])
        if not units:
            continue
        text = units[0][1]
        if doc["source_type"] == "feature request":  # a title repeats by design
            text = text.partition("\n")[2]
        opening = {_key(s) for s in sentences(text) if len(s.split()) >= 6}
        tool = doc["source_tool"]
        votes: Counter = Counter()
        for key in opening:
            votes.update(index.get((tool, key), []))
        if votes:
            earlier, shared = votes.most_common(1)[0]
            # one templated sentence matches unrelated items too often, so a match
            # needs at least two; an opening with one longer sentence is never matched
            if shared >= 2 and shared >= 0.8 * len(opening):
                found[doc["id"]] = found.get(earlier, earlier)
        for key in opening:
            index.setdefault((tool, key), []).append(doc["id"])
    return found
