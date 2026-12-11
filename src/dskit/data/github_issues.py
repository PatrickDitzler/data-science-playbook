"""Download dated user feedback: issues people opened on a large open-source project.

The GitHub search API needs no login. Without a token it allows 10 searches a minute,
and each search returns at most 100 issues. So this takes the first 100 issues from
each of several short windows in every month, which spreads the sample over the year.

Only the issue number and link, the title, the cleaned text, the date, and the labels are
kept. Usernames (as @mentions or in pasted diagnostics), emails, links, IP and MAC
addresses, code, logs, and system-information tables are removed from the text.
"""

from __future__ import annotations

import re
import time
from datetime import date, timedelta

import pandas as pd

SEARCH_URL = "https://api.github.com/search/issues"
REPO = "microsoft/vscode"
WINDOW_STARTS = (1, 6, 11, 16, 21, 26)  # days of the month each search window starts on
SKIP_LABELS = {"spam", "invalid", "testplan-item"}  # test plans are the team's own

# Everything from these lines on is machine-written:
# versions, settings, and system tables.
CUT_AT = re.compile(
    r"^\s*(?:Extension version:|VS Code version:|- VS Code Version:|- OS Version:|"
    r"Does this issue occur when all extensions are disabled|<details>|System Info)",
    re.IGNORECASE | re.MULTILINE,
)
TYPE_LINE = re.compile(r"^\s*Type:\s*<b>([^<]+)</b>\s*$", re.IGNORECASE | re.MULTILINE)
# Details that identify a person. These are removed from the title and the body.
PERSONAL = [
    re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+"),  # email addresses
    re.compile(r"\b[a-z][\w+.-]*:/+\S*", re.IGNORECASE),  # links and file:// paths
    re.compile(r"(?<![\w.])@[\w-]+"),  # @mentions of usernames
    # Folder paths name the person's account:
    # a Windows or Mac user folder, /home/name, ~/...
    re.compile(r"(?:[a-z]:)?[\\/]+(?:users|home)[\\/]+\S*", re.IGNORECASE),
    re.compile(r"~[\\/]\S*"),
    # MAC addresses (aa:bb:cc:dd:ee:ff or aa-bb-cc-dd-ee-ff)
    re.compile(r"\b[0-9a-f]{2}(?:[:-][0-9a-f]{2}){5}\b", re.IGNORECASE),
    # IPv6 addresses: three or more colons, or a "::" shortcut, maybe ending in IPv4.
    # The IPv4 ending is tried first, so "::ffff:140.82.121.5" goes whole,
    # not only "::ffff:140".
    re.compile(
        r"(?<![\w:])(?:(?:[0-9a-f]{1,4}:){3,7}|[0-9a-f]{0,4}(?::[0-9a-f]{1,4})*::(?:[0-9a-f]{1,4}:)*)"
        r"(?:(?:\d{1,3}\.){3}\d{1,3}|[0-9a-f]{1,4})?(?![\w:])",
        re.IGNORECASE,
    ),
    # IPv4 addresses
    re.compile(
        r"(?<![\d.])(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)(?!\d|\.\d)"
    ),
]
# Account names in pasted diagnostics, such as "GitHub Account: name", "Username: name",
# "GitHub ID: [name](...)", "Logged in as name", or "Copilot token for name".
# The label stays and the name goes.
ACCOUNT_NAME = re.compile(
    r"\b((?:account|username|user name|user|login|github id)\s*[:=]"
    r"|(?:logged|signed) in as|copilot token for)\s*\[?[\w.-]+\]?",
    re.IGNORECASE,
)
REMOVE = [
    re.compile(r"<!--.*?-->", re.DOTALL),  # template instructions
    re.compile(r"```.*?(```|$)", re.DOTALL),  # code and logs
    re.compile(r"`[^`\n]*`"),  # inline code
    re.compile(r"!\[[^\]]*\]\([^)]*\)"),  # images
    re.compile(r"<[^>]+>"),  # leftover HTML tags
    re.compile(r"&[a-z]+;|&#\d+;"),  # HTML entities such as &nbsp;
    *PERSONAL,
    re.compile(r"^\s*\|.*$", re.MULTILINE),  # table rows
    re.compile(r"^\s*at .*$", re.MULTILINE),  # stack-trace lines
    re.compile(r"^#+\s*", re.MULTILINE),  # heading marks
]
# Form text that some report buttons add after the title, once the text is on one line.
FORM_TAIL = re.compile(
    r"\s-?\s*(?:Copilot Chat Extension Version|VS Code Version|OS Version):", re.IGNORECASE
)
LONG_DASH = re.compile(rf"\s*{chr(0x2014)}\s*|\s+{chr(0x2013)}\s+")  # em dash, spaced en dash
# Request ids, commit hashes, and other long codes carry no theme.
CODES = re.compile(
    r"\b(?:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}|[0-9a-f]{12,}|[0-9a-f]{4}(?::[0-9a-f]{4,}){2,})\b",
    re.IGNORECASE,
)
# A sign-off at the end often carries the writer's name: "Regards, Ann Lee".
SIGN_OFF = re.compile(
    r"\b(?:best |kind |warm )?(?:regards|sincerely|cheers|thanks|thank you)\b[\s,.!]*"
    r"[^\s.!?]+(?:\s+[^\s.!?]+){0,3}\s*$",
    re.IGNORECASE,
)


def issue_kind(body: str, labels: list[str]) -> str:
    """Return 'bug', 'feature request', or 'other', from the reporter's choice or the labels."""
    found = TYPE_LINE.search(body or "")
    if found:
        kind = found.group(1).strip().lower()
        if "feature" in kind:
            return "feature request"
        if "bug" in kind:
            return "bug"
    if "feature-request" in labels:
        return "feature request"
    if "bug" in labels:
        return "bug"
    return "other"


def clean_issue(title: str, body: str | None, max_chars: int = 1500) -> str:
    """Return the title plus the part of the body a person wrote, as plain text."""
    body = body or ""
    cut = CUT_AT.search(body)
    if cut:
        body = body[: cut.start()]
    body = TYPE_LINE.sub(" ", body)
    for pattern in REMOVE:
        body = pattern.sub(" ", body)
    body = SIGN_OFF.sub("", " ".join(body.split()))
    return tidy(f"{title.strip()}. {body}")[:max_chars]


def tidy(text: str) -> str:
    """Return one-line text after a last pass: form tails, codes, and personal details go."""
    cut = FORM_TAIL.search(text)
    if cut:
        text = text[: cut.start()]
    text = LONG_DASH.sub(", ", text)  # house style: commas, not long dashes
    text = CODES.sub(" ", text)
    for pattern in PERSONAL:  # titles can hold addresses and paths too
        text = pattern.sub(" ", text)
    text = ACCOUNT_NAME.sub(r"\1 ", text)
    return " ".join(text.split())


def mostly_latin(text: str, share: float = 0.9) -> bool:
    """Return True when at least ``share`` of the letters are plain A to Z."""
    letters = [char for char in text if char.isalpha()]
    return bool(letters) and sum(char.isascii() for char in letters) / len(letters) >= share


def windows(first_month: date, months: int = 12):
    """Yield (start, end) dates of the search windows, month by month."""
    for offset in range(months):
        year = first_month.year + (first_month.month - 1 + offset) // 12
        month = (first_month.month - 1 + offset) % 12 + 1
        next_month = date(year + month // 12, month % 12 + 1, 1)
        starts = [date(year, month, day) for day in WINDOW_STARTS]
        for i, start in enumerate(starts):
            end = starts[i + 1] - timedelta(days=1) if i + 1 < len(starts) else next_month
            end = min(end, next_month - timedelta(days=1))
            yield start, end


def _search(start: date, end: date, get) -> list[dict]:
    """Return up to 100 issues created from ``start`` to ``end``, retrying at the rate limit."""
    query = f"repo:{REPO} is:issue created:{start.isoformat()}..{end.isoformat()}"
    for attempt in range(5):
        response = get(
            SEARCH_URL,
            params={"q": query, "sort": "created", "order": "asc", "per_page": 100},
            headers={"Accept": "application/vnd.github+json"},
            timeout=60,
        )
        if response.status_code in (403, 429):  # over the rate limit: wait, then retry
            reset = int(response.headers.get("X-RateLimit-Reset", time.time() + 60))
            time.sleep(max(5, reset - time.time() + 2) * (attempt + 1))
            continue
        response.raise_for_status()
        return response.json()["items"]
    raise RuntimeError(
        f"GitHub search refused requests for {start} to {end} five times, which usually "
        "means the rate limit. Wait a few minutes, then run "
        "uv run poe fetch --only customer_feedback again."
    )


def fetch_issues(first_month: date, months: int = 12, pause: float = 6.5) -> pd.DataFrame:
    """Return the issues from ``months`` whole months from ``first_month``, one row each."""
    import requests

    rows = []
    for start, end in windows(first_month, months):
        for item in _search(start, end, requests.get):
            labels = [label["name"] for label in item.get("labels", [])]
            if "pull_request" in item or SKIP_LABELS & set(labels):
                continue
            rows.append(
                {
                    "number": int(item["number"]),
                    "url": item["html_url"],
                    "text": clean_issue(item["title"], item.get("body")),
                    "date": pd.Timestamp(item["created_at"]).tz_convert(None),
                    "category": issue_kind(item.get("body") or "", labels),
                    "labels": ";".join(sorted(labels)),
                }
            )
        time.sleep(pause)  # stay under 10 searches a minute
    return finish(pd.DataFrame(rows))


def finish(frame: pd.DataFrame) -> pd.DataFrame:
    """Return the frame without rows that carry no theme, each issue marked earlier or later."""
    has_skip_label = (
        frame["labels"].str.split(";").map(lambda found: bool(SKIP_LABELS & set(found)))
    )
    frame = frame[~has_skip_label].copy()
    frame["text"] = frame["text"].map(tidy)
    # Very short texts (such as a title of "Test") carry no theme. The theme words are
    # English, so texts written mostly in other alphabets are dropped too.
    long_enough = frame["text"].str.split().str.len() >= 8
    frame = frame[long_enough & frame["text"].map(mostly_latin)].reset_index(drop=True)
    middle = frame["date"].min() + (frame["date"].max() - frame["date"].min()) / 2
    frame["period"] = (frame["date"] >= middle).map({False: "earlier", True: "later"})
    return frame
