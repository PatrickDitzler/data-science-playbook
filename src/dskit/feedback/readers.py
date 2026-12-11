"""Read each tool's export into common records: documents and their segments.

Part of the feedback context experiment, a work in progress: the record shapes here may
change without notice.

A **document** is one item as its tool sees it: a ticket, a board post, a chat thread, a
call, an interview, or a survey answer. A **segment** is one piece of a document in the
order it was written: a ticket message or a phone turn, a post or a comment, a chat
message, a transcript cue, an interview turn, or a survey comment. Each reader returns::

    documents: {"id", "source_tool", "source_type", "origin_channel", "link", "customer",
                "created_at", "fields"}
    segments:  {"id", "document_id", "position", "speaker_role", "raw_text"}

``id`` is ``"<tool>:<the tool's own id>"``. ``customer`` is the account id found from an
email domain or a company name in ``accounts.csv``, or None. ``fields`` holds the
tool's own structured fields. Text is kept exactly as exported: nothing is cleaned here.
Readers see only the exports folder.
"""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

_LINK = "https://{host}.quillmere.example/{path}"
_TURN = re.compile(r"^(Agent|Customer|Interviewer|Participant): ?(.*)$")
_CUE = re.compile(r"^<v ([^>]+)>(.*)$")
_ROLES = {"Agent": "agent", "Customer": "customer", "Interviewer": "interviewer",
          "Participant": "customer"}  # fmt: skip


class _Accounts:
    """Find a customer's account id from an email address or a company name."""

    def __init__(self, exports: Path):
        self.rows = {}
        path = exports / "accounts.csv"
        if path.exists():
            with open(path, encoding="utf-8", newline="") as handle:
                self.rows = {row["account_id"]: row for row in csv.DictReader(handle)}
        self.by_domain = {row["domain"]: key for key, row in self.rows.items()}
        names = [row["name"] for row in self.rows.values()]
        # a name shared by two accounts could be either, so it links to neither
        self.by_name = {
            row["name"]: key for key, row in self.rows.items() if names.count(row["name"]) == 1
        }

    def from_email(self, email: str | None) -> str | None:
        return self.by_domain.get(str(email or "").rsplit("@", 1)[-1].lower())

    def fields(self, account: str | None) -> dict:
        row = self.rows.get(account or "")
        return {"customer_segment": row["segment"], "customer_plan": row["plan"]} if row else {}


def _document(tool, native, source_type, channel, link, customer, created, fields, accounts):
    return {"id": f"{tool}:{native}", "source_tool": tool, "source_type": source_type,
            "origin_channel": channel, "link": link, "customer": customer, "created_at": created,
            "fields": {**fields, **accounts.fields(customer)}}  # fmt: skip


def _segments(document_id: str, pieces: list[tuple[str, str]]) -> list[dict]:
    """Return one segment per (speaker role, text) piece, numbered in order."""
    return [{"id": f"{document_id}#{position}", "document_id": document_id,
             "position": position, "speaker_role": role, "raw_text": text}
            for position, (role, text) in enumerate(pieces)]  # fmt: skip


def _turns(text: str, default: str) -> list[tuple[str, str]]:
    """Split ``Speaker: words`` lines into turns; other lines join the turn before them."""
    turns: list[tuple[str, str]] = []
    for line in text.splitlines():
        match = _TURN.match(line)
        if match:
            turns.append((_ROLES[match.group(1)], match.group(2)))
        elif line.strip() and turns:
            turns[-1] = (turns[-1][0], f"{turns[-1][1]}\n{line}")
        elif line.strip():
            turns.append((default, line))
    return turns


def read_helpdesk(exports: Path, accounts: _Accounts) -> tuple[list, list]:
    """Read the help desk's pages of tickets, following ``next_page`` from the first."""
    documents, segments = [], []
    page = exports / "helpdesk" / "tickets_page_001.json"
    while page is not None:
        body = json.loads(page.read_text(encoding="utf-8"))
        for ticket in body["tickets"]:
            customer = accounts.from_email(ticket["requester"]["email"])
            events = ticket["events"]
            fields = {key: ticket[key] for key in ("subject", "status", "priority", "product_area",
                                                   "solved_at", "time_to_resolve_hours")}  # fmt: skip
            fields["touches"] = len(events)
            doc = _document("helpdesk", ticket["id"], "support ticket", events[0]["via"],
                            _LINK.format(host="desk", path=f"tickets/{ticket['id']}"), customer,
                            ticket["created_at"], fields, accounts)  # fmt: skip
            pieces = []
            for event in events:
                if event["via"] == "phone":
                    pieces += _turns(event["body"], event["author_role"])
                else:
                    pieces.append((event["author_role"], event["body"]))
            documents.append(doc)
            segments += _segments(doc["id"], pieces)
        page = page.parent / body["next_page"] if body.get("next_page") else None
    return documents, segments


def read_board(exports: Path, accounts: _Accounts) -> tuple[list, list]:
    """Read the feedback board: each post is a document, and its comments are segments."""
    documents, segments = [], []
    body = json.loads((exports / "board" / "posts.json").read_text(encoding="utf-8"))
    for post in body["posts"]:
        customer = accounts.from_email(post["author"]["email"])
        fields = {"title": post["title"], "votes": post["votes"], "status": post["status"],
                  "comments": len(post["comments"])}  # fmt: skip
        doc = _document("board", post["id"], "feature request", "feedback board",
                        _LINK.format(host="ideas", path=f"posts/{post['id']}"), customer,
                        post["created_at"], fields, accounts)  # fmt: skip
        pieces = [("customer", f"{post['title']}\n\n{post['details']}")]
        pieces += [("staff" if c["is_staff"] else "customer", c["body"]) for c in post["comments"]]
        documents.append(doc)
        segments += _segments(doc["id"], pieces)
    return documents, segments


def read_chat(exports: Path, accounts: _Accounts) -> tuple[list, list]:
    """Read the team chat channel: a thread, or a message with no replies, is a document."""
    folder = exports / "chat"
    users = json.loads((folder / "users.json").read_text(encoding="utf-8"))
    threads: dict[str, list] = {}
    for day in sorted((folder / "customer-feedback").glob("*.json")):
        for message in json.loads(day.read_text(encoding="utf-8")):
            threads.setdefault(message.get("thread_ts", message["ts"]), []).append(message)
    documents, segments = [], []
    for ts, messages in threads.items():
        messages.sort(key=lambda message: float(message["ts"]))
        first = messages[0]
        is_bot = users.get(first["user"], {}).get("is_bot", False)
        fields = {"channel": "customer-feedback", "replies": len(messages) - 1,
                  "posted_by": users.get(first["user"], {}).get("name")}  # fmt: skip
        created = _from_epoch(ts)
        doc = _document("chat", ts, "internal message", "team chat",
                        _LINK.format(host="chat", path=f"customer-feedback/p{ts.replace('.', '')}"),
                        None, created, fields, accounts)  # fmt: skip
        pieces = [("bot" if users.get(m["user"], {}).get("is_bot") else "staff", m["text"])
                  for m in messages]  # fmt: skip
        if is_bot:
            doc["fields"]["bot"] = True
        documents.append(doc)
        segments += _segments(doc["id"], pieces)
    return documents, segments


def _from_epoch(ts: str) -> str:
    return datetime.fromtimestamp(float(ts.split(".")[0]), UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def read_calls(exports: Path, accounts: _Accounts) -> tuple[list, list]:
    """Read the call recorder: a JSON file per call, and its WebVTT transcript."""
    documents, segments = [], []
    for meta_path in sorted((exports / "calls").glob("*.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        roles = {p["name"]: ("host" if p["role"] == "host" else "prospect")
                 for p in meta["participants"]}  # fmt: skip
        guests = [p for p in meta["participants"] if p["role"] != "host"]
        customer = accounts.from_email(guests[0]["email"]) if guests else None
        fields = {"title": meta["title"], "duration_seconds": meta["duration_seconds"],
                  "participants": len(meta["participants"])}  # fmt: skip
        doc = _document("calls", meta["id"], "sales call", "video call",
                        _LINK.format(host="calls", path=f"recordings/{meta['id']}"), customer,
                        meta["started_at"], fields, accounts)  # fmt: skip
        vtt = (meta_path.parent / meta["transcript_file"]).read_text(encoding="utf-8")
        pieces = []
        for line in vtt.splitlines():
            match = _CUE.match(line)
            if match:
                pieces.append((roles.get(match.group(1), "unknown"), match.group(2)))
        documents.append(doc)
        segments += _segments(doc["id"], pieces)
    return documents, segments


def read_interviews(exports: Path, accounts: _Accounts) -> tuple[list, list]:
    """Read the interview transcripts: a header of ``Key: value`` lines, then the turns."""
    documents, segments = [], []
    for path in sorted((exports / "interviews").glob("*.txt")):
        text = path.read_text(encoding="utf-8")
        header, _, body = text.partition("\n\n")
        meta = dict(line.split(": ", 1) for line in header.splitlines())
        customer = accounts.by_name.get(meta.get("Company", ""))
        fields = {"title": meta["Interview"], "turns": 0}
        doc = _document("interviews", path.stem, "customer interview", "interview",
                        _LINK.format(host="research", path=f"interviews/{path.stem}"), customer,
                        f"{meta['Date']}T00:00:00Z", fields, accounts)  # fmt: skip
        pieces = _turns(body, "unknown")
        doc["fields"]["turns"] = len(pieces)
        documents.append(doc)
        segments += _segments(doc["id"], pieces)
    return documents, segments


def read_survey(exports: Path, accounts: _Accounts) -> tuple[list, list]:
    """Read the survey CSV: each answer is a document, with its comment as the one segment."""
    documents, segments = [], []
    with open(exports / "survey" / "responses.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            customer = accounts.from_email(row["email"])
            doc = _document("survey", row["response_id"], "survey answer", "survey",
                            _LINK.format(host="survey", path=f"responses/{row['response_id']}"),
                            customer, row["submitted_at"], {"score": int(row["score"])}, accounts)  # fmt: skip
            documents.append(doc)
            if row["comment"].strip():
                segments += _segments(doc["id"], [("customer", row["comment"])])
    return documents, segments


#: one reader per tool, in the order they are read
READERS: dict[str, Callable[[Path, _Accounts], tuple[list, list]]] = {
    "helpdesk": read_helpdesk,
    "board": read_board,
    "chat": read_chat,
    "calls": read_calls,
    "interviews": read_interviews,
    "survey": read_survey,
}


def read_releases(exports: str | Path) -> list[dict]:
    """Return the product's releases, oldest first: ``{"version", "released_on"}``."""
    path = Path(exports) / "releases.csv"
    if not path.exists():
        return []
    with open(path, encoding="utf-8", newline="") as handle:
        rows = [{"version": row["version"], "released_on": row["released_on"]}
                for row in csv.DictReader(handle)]  # fmt: skip
    return sorted(rows, key=lambda row: row["released_on"])


def read_all(exports: str | Path) -> tuple[list[dict], list[dict]]:
    """Return every document and segment from the exports folder, tool by tool."""
    exports = Path(exports)
    accounts = _Accounts(exports)
    documents, segments = [], []
    for read in READERS.values():
        found, pieces = read(exports, accounts)
        documents += found
        segments += pieces
    return documents, segments
