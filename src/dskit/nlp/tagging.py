"""Put a theme and a subcategory from a fixed list on every piece of feedback.

The list, a taxonomy, is a CSV file with ``theme``, ``subcategory``, and ``definition``
columns and an ``other`` row. Two backends can answer:

* ``chat``: a chat model reads one item at a time, through :func:`dskit.llm.ask`, and
  answers in three labeled lines.
* ``decisions``: a decisions model, through :func:`dskit.decisions.decide`, chooses the
  theme first and then a subcategory of that theme, with a probability for each option.

Answers are saved to a CSV as they arrive, so a long run can stop and start again where
it left off.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Sequence
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from dskit import decisions, llm
from dskit.nlp.themes import mask_contact_details

OTHER = "other"
COLUMNS = ("theme", "subcategory", "definition")
#: What the feedback is about, as the prompts say it. Pass ``subject`` for other feedback.
SUBJECT = "a code editor"
PROMPT = """Sort this feedback about {subject} into one theme and one subcategory.

Choose from this list. Each line is: theme | subcategory: what it covers.
{options}

Feedback: {text}

Answer in exactly three lines, with names copied from the list:
Theme: <theme>
Subcategory: <subcategory>
Quote: <a few words copied from the feedback>"""
_LINE = re.compile(r"^\W*(theme|subcategory|quote)\W*:\s*(.*?)\s*$", re.IGNORECASE)
THEME_QUESTION = "Which theme best describes this feedback about {subject}?"
SUBCATEGORY_QUESTION = (
    "Which subcategory of the theme '{theme}' best describes this feedback about {subject}?"
)


def load_taxonomy(path: str | Path) -> pd.DataFrame:
    """Return the taxonomy table after checking it has the shape the tagger needs."""
    table = pd.read_csv(path, dtype=str).fillna("")
    if list(table.columns) != list(COLUMNS):
        raise ValueError(f"{path} must have exactly the columns {', '.join(COLUMNS)}.")
    table = table.apply(lambda column: column.str.strip())
    if (table == "").any().any():
        raise ValueError(
            f"{path} has an empty cell. Fill in every theme, subcategory, and definition."
        )
    if table["subcategory"].duplicated().any():
        raise ValueError(f"{path} names a subcategory twice. Give each subcategory its own name.")
    if not ((table["theme"] == OTHER) & (table["subcategory"] == OTHER)).any():
        raise ValueError(f"{path} has no '{OTHER},{OTHER}' row, so some items would have no place.")
    return table


def excerpt(text: str, max_chars: int = 250) -> str:
    """Return the text on one line, cut at a word boundary to at most ``max_chars``."""
    text = " ".join(str(text).split())
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 3].rsplit(" ", 1)[0] + "..."


def build_prompt(
    text: str, taxonomy: pd.DataFrame, max_chars: int = 250, subject: str = SUBJECT
) -> str:
    """Return the prompt for one item: the list, the masked excerpt, and the answer format.

    ``subject`` says what the feedback is about, such as ``"a bank's phone app"``.
    """
    options = "\n".join(
        f"{row.theme} | {row.subcategory}: {row.definition}" for row in taxonomy.itertuples()
    )
    return PROMPT.format(
        subject=subject, options=options, text=excerpt(mask_contact_details(text), max_chars)
    )


def parse_answer(answer: str, taxonomy: pd.DataFrame) -> dict | None:
    """Return the theme, subcategory, and quote, or None when the answer is a format failure.

    Letter case and marks around the names do not matter. An answer is a format failure
    when a line is missing or the theme and subcategory are not a pair in the taxonomy.
    """
    found = {}
    for line in str(answer).splitlines():
        match = _LINE.match(line)
        if match and match.group(1).lower() not in found:
            found[match.group(1).lower()] = match.group(2).strip(" \"'*.`")
    if not {"theme", "subcategory"} <= found.keys():
        return None
    pairs = {
        (theme.lower(), sub.lower()): (theme, sub)
        for theme, sub in zip(taxonomy["theme"], taxonomy["subcategory"], strict=True)
    }
    pair = pairs.get((found["theme"].lower(), found["subcategory"].lower()))
    if pair is None:
        return None
    return {"theme": pair[0], "subcategory": pair[1], "quote": found.get("quote", "")}


def answer_key(prompt: str, taxonomy_path: str | Path, model: str) -> str:
    """Return a short hash of the prompt (which holds the text), the taxonomy file, and the model.

    A changed text, prompt, taxonomy, or model gives a new key, so old answers are not reused.
    """
    digest = hashlib.sha256()
    for part in (str(prompt).encode("utf-8"), Path(taxonomy_path).read_bytes(), model.encode()):
        digest.update(hashlib.sha256(part).digest())
    return digest.hexdigest()[:16]


def _short_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:8]


def decide_pair(
    text: str,
    taxonomy: pd.DataFrame,
    decide: Callable[..., dict],
    *,
    subject: str = SUBJECT,
    **found,
) -> dict:
    """Ask a decisions model for the theme, then for a subcategory of that theme only.

    A theme's options are described by its subcategories' definitions. A theme with one
    subcategory, such as "other", needs no second question. ``cost`` and ``input_tokens``
    add up both questions, and are None when the service did not report them.
    ``subject`` says what the feedback is about.
    """
    themes = {
        theme: "; ".join(f"{row.subcategory}: {row.definition}" for row in rows.itertuples())
        for theme, rows in taxonomy.groupby("theme", sort=False)
    }
    first = decide(text, THEME_QUESTION.format(subject=subject), themes, **found)
    result = {
        "theme": first["choice"],
        "subcategory": None,
        "theme_probabilities": first["probabilities"],
        "subcategory_probabilities": None,
        "cost": first["cost"],
        "input_tokens": first["input_tokens"],
        "failure": first["failure"],
    }
    if first["choice"] is None:
        return result
    subs = taxonomy[taxonomy["theme"] == first["choice"]]
    if len(subs) == 1:
        only = subs["subcategory"].iloc[0]
        return {**result, "subcategory": only, "subcategory_probabilities": {only: 1.0}}
    second = decide(
        text,
        SUBCATEGORY_QUESTION.format(theme=first["choice"], subject=subject),
        dict(zip(subs["subcategory"], subs["definition"], strict=True)),
        **found,
    )
    for part in ("cost", "input_tokens"):
        both = (first[part], second[part])
        result[part] = None if None in both else both[0] + both[1]
    return {
        **result,
        "subcategory": second["choice"],
        "subcategory_probabilities": second["probabilities"],
        "failure": second["failure"],
    }


def parse_decision(answer: str, taxonomy: pd.DataFrame) -> dict | None:
    """Return the tags and ``confidence`` from a saved decisions answer, or None on failure.

    ``confidence`` is the probability of the chosen theme times that of the chosen
    subcategory within it, or None when the service sent no probabilities.
    """
    saved = json.loads(answer)
    pairs = set(zip(taxonomy["theme"], taxonomy["subcategory"], strict=True))
    if (saved["theme"], saved["subcategory"]) not in pairs:
        return None
    theme_p = (saved["theme_probabilities"] or {}).get(saved["theme"])
    sub_p = (saved["subcategory_probabilities"] or {}).get(saved["subcategory"])
    confidence = None if theme_p is None or sub_p is None else theme_p * sub_p
    return {"theme": saved["theme"], "subcategory": saved["subcategory"], "quote": "",
            "confidence": confidence}  # fmt: skip


def tag(
    texts: Sequence[str],
    taxonomy_path: str | Path,
    answers_path: str | Path,
    model: str = llm.LOCAL_MODEL,
    *,
    backend: str = "chat",
    batch_size: int = 16,
    max_chars: int = 250,
    subject: str = SUBJECT,
    ask: Callable[..., list[str]] = llm.ask,
    decide: Callable[..., dict] = decisions.decide,
    **ask_options,
) -> pd.DataFrame:
    """Return one row per text: the raw answer, the parsed tags, and ``format_failure``.

    ``backend`` is ``"chat"`` (``model`` and ``ask_options`` go to ``ask``) or
    ``"decisions"`` (the settings in :mod:`dskit.decisions` choose the model). With
    ``"decisions"`` the rows also hold ``confidence`` and ``cost``, and the saved answer
    is JSON that keeps both questions' probabilities and the cost. ``subject`` says what
    the feedback is about. The default is a code editor, so pass your own for other feedback.

    Answers already in ``answers_path`` are reused. New ones are added to it after every
    batch, so a stopped run loses at most one batch. The key also holds the model name,
    a hash of the endpoint address if one is set, and the chat answer options other than
    ``device``. So another model, another endpoint, or a longer answer limit never reuses
    old answers. The subject is part of every question, so another subject does not either.
    The local chat model is loaded once for the whole run, and only if an answer is missing.
    """
    taxonomy = load_taxonomy(taxonomy_path)
    answers_path = Path(answers_path)
    if backend == "chat":
        name = llm.describe(model)
        found = llm.endpoint()
        if found:  # the address can name a private server, so only its hash is kept
            name += " at " + _short_hash(found["base_url"])
        options = sorted((key, value) for key, value in ask_options.items() if key != "device")
        name += f" {options}" if options else ""
        inputs = [build_prompt(text, taxonomy, max_chars, subject) for text in texts]
        key_texts = inputs
        read = parse_answer
        # Without this, the default ``ask`` would load the local model again for every batch.
        # The loaded model stays out of the key, so saved answers are still reused.
        load_once = ask is llm.ask and found is None and "model" not in ask_options
        loaded: dict = {}

        def answer(batch: list[str]) -> list[str]:
            if load_once and not loaded:
                loaded["model"], loaded["tokenizer"] = llm.load_local(model)
            return ask(batch, model, **ask_options, **loaded)

    elif backend == "decisions":
        found = decisions.endpoint()
        if found is None:
            raise ValueError(
                "No key for the decisions endpoint. Set DSKIT_DECISIONS_API_KEY in the "
                "environment (never in a file), then run again."
            )
        name = decisions.describe() + " at " + _short_hash(found["base_url"])
        inputs = [excerpt(mask_contact_details(text), max_chars) for text in texts]
        questions = [
            THEME_QUESTION.format(subject=subject),
            SUBCATEGORY_QUESTION.format(theme="{theme}", subject=subject),
        ]
        key_texts = [json.dumps([*questions, text]) for text in inputs]
        read = parse_decision

        def answer(batch: list[str]) -> list[str]:
            return [
                json.dumps(decide_pair(text, taxonomy, decide, subject=subject, **found))
                for text in batch
            ]

    else:
        raise ValueError(f"backend must be 'chat' or 'decisions', not {backend!r}.")
    keys = [answer_key(text, taxonomy_path, name) for text in key_texts]
    saved = {}
    if answers_path.exists():
        old = pd.read_csv(answers_path, dtype=str, keep_default_na=False)
        saved = dict(zip(old["key"], old["answer"], strict=True))
    todo = list(dict.fromkeys(key for key in keys if key not in saved))
    input_for = dict(zip(keys, inputs, strict=True))
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        new = answer([input_for[key] for key in batch])
        rows = pd.DataFrame({"key": batch, "model": name, "answer": new})
        rows.to_csv(answers_path, mode="a", header=not answers_path.exists(), index=False)
        saved.update(zip(batch, new, strict=True))
    parsed = [read(saved[key], taxonomy) for key in keys]
    tags = pd.DataFrame(
        {
            "answer": [saved[key] for key in keys],
            "theme": [tags["theme"] if tags else None for tags in parsed],
            "subcategory": [tags["subcategory"] if tags else None for tags in parsed],
            "quote": [tags["quote"] if tags else None for tags in parsed],
            "format_failure": [tags is None for tags in parsed],
        }
    )
    if backend == "decisions":
        tags["confidence"] = [(t or {}).get("confidence") for t in parsed]
        tags["cost"] = [json.loads(saved[key])["cost"] for key in keys]
    return tags


def has_probabilities(tags: pd.DataFrame) -> bool:
    """Return True when the backend gave at least one item a ``confidence``."""
    return "confidence" in tags and bool(tags["confidence"].notna().any())


def needs_person(tags: pd.DataFrame, threshold: float = 0.5) -> pd.DataFrame:
    """Return the items whose ``confidence`` is under ``threshold``, format failures included."""
    return tags[tags["confidence"].astype(float).fillna(0.0) < threshold]


def accuracy_by_band(
    confidence: Sequence[float | None], right: Sequence[bool], edges: Sequence[float] = (0.5, 0.8)
) -> pd.DataFrame:
    """Return items, right answers, and accuracy in each band of ``confidence``.

    Bands run from one edge up to, but not including, the next. Items with no
    confidence, such as format failures, get a band of their own.
    """
    bounds = [-np.inf, *edges, np.inf]
    labels = [f"under {edges[0]}"]
    labels += [f"{low} to under {high}" for low, high in pairwise(edges)]
    labels += [f"{edges[-1]} and over"]
    band = pd.cut(pd.Series(confidence, dtype=float), bounds, right=False, labels=labels)
    band = band.cat.add_categories("no confidence").fillna("no confidence")
    table = (
        pd.DataFrame({"band": band, "right": list(right)})
        .groupby("band", observed=False)["right"]
        .agg(items="size", right="sum")
    )
    table["accuracy"] = table["right"] / table["items"].replace(0, np.nan)
    return table


def summarize(tags: pd.DataFrame, by: str | None = None) -> pd.DataFrame:
    """Return counts and shares of each theme and subcategory, split by ``by`` if given.

    Format failures are their own row, so the shares add up to 100%.
    """
    filled = tags.fillna({"theme": "format failure", "subcategory": "format failure"})
    keys = ["theme", "subcategory"]
    if by is None:
        counts = filled.groupby(keys).size().rename("items").to_frame()
        counts["share %"] = (100 * counts["items"] / counts["items"].sum()).round(1)
        return counts.sort_values("items", ascending=False)
    counts = pd.crosstab([filled["theme"], filled["subcategory"]], filled[by])
    return (100 * counts / counts.sum()).round(1)
