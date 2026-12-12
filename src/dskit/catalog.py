"""Find templates and worked examples using the same words readers see in the guides."""

from __future__ import annotations

import re
from dataclasses import dataclass

from dskit import settings


@dataclass(frozen=True)
class Entry:
    name: str
    title: str
    kind: str
    introduction: str

    @property
    def path(self) -> str:
        if self.kind == "Worked example":
            return f"examples/{self.name}/README.md"
        return f"templates/{self.name}.ipynb"

    @property
    def command(self) -> str:
        folder = self.name.split("/")[-1].replace("_", "-")
        return f"uv run dskit new {self.name} my-{folder}"


def entries() -> list[Entry]:
    """Read descriptions from the index and introductions from the notebooks and guides."""
    index = (settings.ROOT / "docs/index.md").read_text(encoding="utf-8")
    # Read the same table whether template names are links or plain inline code.
    index = re.sub(r"\[(`[\w/-]+`)\]\([^)]+\)", r"\1", index)
    descriptions = dict(re.findall(r"^\| `([\w/-]+)` \| ([^|]+) \|$", index, re.MULTILINE))
    items = []
    templates = settings.ROOT / "templates"
    for path in sorted(templates.glob("*/*.py")):
        name = path.relative_to(templates).with_suffix("").as_posix()
        title = descriptions.get(name, path.stem.replace("_", " "))
        kind = "Recipe" if title.startswith("recipes: ") else "Template"
        intro = path.read_text(encoding="utf-8").split("# %% [markdown]", 1)[-1].split("# %%", 1)[0]
        items.append(Entry(name, title.removeprefix("recipes: "), kind, intro))
    examples = settings.ROOT / "examples"
    for path in sorted(examples.glob("*/*/README.md")):
        name = path.parent.relative_to(examples).as_posix()
        intro = path.read_text(encoding="utf-8").split("\n## ", 1)[0]
        items.append(Entry(name, intro.splitlines()[0].removeprefix("# "), "Worked example", intro))
    return items


def search(query: str) -> list[Entry]:
    """Match every search word, putting matches in names and titles first."""
    words = re.findall(r"[^\W_]+", query.casefold())
    if not words:
        return []
    matches = []
    for item in entries():
        heading = f"{item.name} {item.kind} {item.title}".casefold()
        intro = re.sub(r"\]\([^)]+\)", "]", item.introduction).casefold()
        if all(word in heading or word in intro for word in words):
            matches.append((sum(word in heading for word in words), item))
    return [item for _, item in sorted(matches, key=lambda match: -match[0])]
