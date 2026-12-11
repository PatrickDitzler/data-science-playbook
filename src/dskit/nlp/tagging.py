"""Put a theme and a subcategory from a fixed list on every piece of feedback.

The list, a taxonomy, is a CSV file with ``theme``, ``subcategory``, and ``definition``
columns and an ``other`` row. A chat model reads one item at a time, through
:func:`dskit.llm.ask`, and answers in three labeled lines. Answers are saved to a CSV as
they arrive, so a long run can stop and start again where it left off.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Sequence
from pathlib import Path

import pandas as pd

from dskit import llm
from dskit.nlp.themes import mask_contact_details

OTHER = "other"
COLUMNS = ("theme", "subcategory", "definition")
PROMPT = """Sort this feedback about a code editor into one theme and one subcategory.

Choose from this list. Each line is: theme | subcategory: what it covers.
{options}

Feedback: {text}

Answer in exactly three lines, with names copied from the list:
Theme: <theme>
Subcategory: <subcategory>
Quote: <a few words copied from the feedback>"""
_LINE = re.compile(r"^\W*(theme|subcategory|quote)\W*:\s*(.*?)\s*$", re.IGNORECASE)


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


def build_prompt(text: str, taxonomy: pd.DataFrame, max_chars: int = 250) -> str:
    """Return the prompt for one item: the list, the masked excerpt, and the answer format."""
    options = "\n".join(
        f"{row.theme} | {row.subcategory}: {row.definition}" for row in taxonomy.itertuples()
    )
    return PROMPT.format(options=options, text=excerpt(mask_contact_details(text), max_chars))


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


def tag(
    texts: Sequence[str],
    taxonomy_path: str | Path,
    answers_path: str | Path,
    model: str = llm.LOCAL_MODEL,
    *,
    batch_size: int = 16,
    max_chars: int = 250,
    ask: Callable[..., list[str]] = llm.ask,
    **ask_options,
) -> pd.DataFrame:
    """Return one row per text: the raw answer, the parsed tags, and ``format_failure``.

    Answers already in ``answers_path`` are reused. New ones are added to it after every
    batch, so a stopped run loses at most one batch. The key also holds the model name
    that :func:`dskit.llm.describe` reports, a hash of the endpoint address if one is set,
    and the answer options other than ``device``. So a hosted model, another endpoint, or
    a longer answer limit never reuses old answers.
    """
    taxonomy = load_taxonomy(taxonomy_path)
    answers_path = Path(answers_path)
    name = llm.describe(model)
    found = llm.endpoint()
    if found:  # the address can name a private server, so only its hash is kept
        name += " at " + hashlib.sha256(found["base_url"].encode()).hexdigest()[:8]
    options = sorted((key, value) for key, value in ask_options.items() if key != "device")
    name += f" {options}" if options else ""
    prompts = [build_prompt(text, taxonomy, max_chars) for text in texts]
    keys = [answer_key(prompt, taxonomy_path, name) for prompt in prompts]
    saved = {}
    if answers_path.exists():
        old = pd.read_csv(answers_path, dtype=str, keep_default_na=False)
        saved = dict(zip(old["key"], old["answer"], strict=True))
    todo = list(dict.fromkeys(key for key in keys if key not in saved))
    prompt_for = dict(zip(keys, prompts, strict=True))
    answers_path.parent.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(todo), batch_size):
        batch = todo[start : start + batch_size]
        new = ask([prompt_for[key] for key in batch], model, **ask_options)
        rows = pd.DataFrame({"key": batch, "model": name, "answer": new})
        rows.to_csv(answers_path, mode="a", header=not answers_path.exists(), index=False)
        saved.update(zip(batch, new, strict=True))
    parsed = [parse_answer(saved[key], taxonomy) for key in keys]
    return pd.DataFrame(
        {
            "answer": [saved[key] for key in keys],
            "theme": [tags["theme"] if tags else None for tags in parsed],
            "subcategory": [tags["subcategory"] if tags else None for tags in parsed],
            "quote": [tags["quote"] if tags else None for tags in parsed],
            "format_failure": [tags is None for tags in parsed],
        }
    )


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
