"""The agent guidance files stay small, well-formed, and pointing at things that exist."""

from __future__ import annotations

import importlib
import re
import tomllib

import pytest

from dskit import cli, settings

ROOT = settings.ROOT
AI = ROOT / "ai"
AGENTS_DIR = AI / "agents"
SKILLS_DIR = AI / "skills"
PITFALLS = ROOT / "docs" / "pitfalls.md"

SKILLS = {
    "start-project",
    "plan-validation",
    "check-data",
    "review-analysis",
    "explain-results",
    "write-clearly",
}
REVIEWERS = {
    "evidence-auditor",
    "leakage-auditor",
    "fit-auditor",
    "evaluation-skeptic",
    "stats-skeptic",
}
LOCAL_HEADINGS = [
    "Use this when",
    "Your data needs",
    "Steps",
    "A good result looks like",
    "Watch out for",
]
#: pitfalls and the glossary grew when every entry got the plain-words layout (plan section 22)
LINE_LIMITS = {"AGENTS.md": 80, "docs/pitfalls.md": 300, "docs/glossary.md": 200}
PATH_PREFIXES = ("ai/", "app/", "data/", "docs/", "examples/", "src/", "templates/", "tests/")
#: git-ignored folders the scripts and notebooks create; a fresh clone does not have them
LOCAL_ONLY = ("data/raw/", "data/processed/", "data/outputs/")
CATEGORIES = sorted(folder for folder in (ROOT / "templates").iterdir() if folder.is_dir())
#: thin files that let some tools list the skills and roles as their own (docs/ai-tools.md)
SKILL_POINTERS = [ROOT / ".agents" / "skills", ROOT / ".claude" / "skills"]
AGENT_POINTERS = ROOT / ".claude" / "agents"
#: the guidance in ai/ and AGENTS.md must work with any assistant, so it names none
TOOL_WORDS = re.compile(
    r"\b(Claude|Codex|Cursor|Copilot|Gemini|Grok|Antigravity|OpenCode|Aider|Bash|mktemp)\b"
    r"|\bsub-?agents?\b|\.claude/",
    re.IGNORECASE,
)


def guidance_files():
    files = [ROOT / "AGENTS.md", AI / "README.md", PITFALLS, ROOT / "docs" / "glossary.md"]
    files += [category / "AGENTS.md" for category in CATEGORIES]
    files += sorted(AGENTS_DIR.glob("*.md")) + sorted(SKILLS_DIR.glob("*.md"))
    return files


def relative(path):
    return path.relative_to(ROOT).as_posix()


def frontmatter(path) -> dict[str, str]:
    text = path.read_text(encoding="utf-8")
    match = re.match(r"---\n(.*?)\n---\n", text, re.DOTALL)
    assert match, f"{relative(path)} has no frontmatter"
    return dict(line.split(":", 1) for line in match.group(1).splitlines() if ":" in line)


def n_lines(path) -> int:
    return len(path.read_text(encoding="utf-8").splitlines())


def headings(path, level: str) -> list[str]:
    pattern = rf"^{level} (.+)$"
    return re.findall(pattern, path.read_text(encoding="utf-8"), re.MULTILINE)


def slug(heading: str) -> str:
    return re.sub(r"[^a-z0-9 -]", "", heading.lower()).replace(" ", "-")


def test_root_files_and_limits():
    # With no CLAUDE.md, tools that would read it read AGENTS.md instead (docs/ai-tools.md).
    assert not (ROOT / "CLAUDE.md").exists()
    for name, limit in LINE_LIMITS.items():
        assert n_lines(ROOT / name) <= limit, f"{name} is over {limit} lines"


def test_skills():
    assert {path.stem for path in SKILLS_DIR.glob("*.md")} == SKILLS
    for name in SKILLS:
        path = SKILLS_DIR / f"{name}.md"
        assert n_lines(path) <= 60, f"{relative(path)} is over 60 lines"
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("# ") and lines[2].startswith("Use this "), relative(path)


def test_agents():
    assert {path.stem for path in AGENTS_DIR.glob("*.md")} == REVIEWERS
    for path in AGENTS_DIR.glob("*.md"):
        assert n_lines(path) <= 50, f"{relative(path)} is over 50 lines"
        lines = path.read_text(encoding="utf-8").splitlines()
        assert lines[0].startswith("# ") and lines[2].startswith("Role: "), relative(path)


@pytest.mark.parametrize(
    "path",
    [ROOT / "AGENTS.md", AI / "README.md", *SKILLS_DIR.glob("*.md"), *AGENTS_DIR.glob("*.md")]
    + [category / "AGENTS.md" for category in CATEGORIES],
    ids=relative,
)
def test_guidance_names_no_tool(path):
    found = TOOL_WORDS.findall(path.read_text(encoding="utf-8"))
    assert not found, f"{relative(path)} names a specific AI tool or tool feature: {found}"


def test_ai_readme_lists_everything():
    text = (AI / "README.md").read_text(encoding="utf-8")
    assert set(re.findall(r"\]\(skills/([a-z-]+)\.md\)", text)) == SKILLS
    assert set(re.findall(r"\]\(agents/([a-z-]+)\.md\)", text)) == REVIEWERS


def pointer_files():
    files = []
    for base in SKILL_POINTERS:
        files += sorted(base.glob("*/SKILL.md"))
    return files + sorted(AGENT_POINTERS.glob("*.md"))


def test_every_skill_and_agent_has_its_pointers():
    for base in SKILL_POINTERS:
        assert {path.parent.name for path in base.glob("*/SKILL.md")} == SKILLS, relative(base)
    assert {path.stem for path in AGENT_POINTERS.glob("*.md")} == REVIEWERS


@pytest.mark.parametrize("path", pointer_files(), ids=relative)
def test_pointer_files_are_thin_and_point_at_ai(path):
    name = path.parent.name if path.name == "SKILL.md" else path.stem
    meta = frontmatter(path)
    assert meta.get("name", "").strip() == name
    assert meta.get("description", "").strip()
    body = path.read_text(encoding="utf-8").split("\n---\n", 1)[1]
    assert n_lines(path) <= 10 and len(body.strip().splitlines()) == 1, "keep pointers to one line"
    targets = re.findall(r"`(ai/[a-z]+/[a-z-]+\.md)`", body)
    folder = "skills" if path.name == "SKILL.md" else "agents"
    assert targets == [f"ai/{folder}/{name}.md"]
    assert (ROOT / targets[0]).exists(), f"{relative(path)} points at a missing file"


@pytest.mark.parametrize("name", sorted(REVIEWERS))
def test_reviewers_are_read_only_and_share_the_report(name):
    text = (AGENTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    assert "Never download data and never write a file in the repo" in " ".join(text.split())
    for field in ["Verdict: PASS | CONCERNS | FAIL", "Evidence:", "In plain words:", "Fix:"]:
        assert field in text
    assert "Checked and found fine:" in text and "Could not check:" in text
    # A tool that can enforce it gets no write access either.
    meta = frontmatter(AGENT_POINTERS / f"{name}.md")
    blocked = {tool.strip() for tool in meta["disallowedTools"].split(",")}
    assert {"Edit", "Write", "NotebookEdit"} <= blocked
    allowed = {tool.strip() for tool in meta.get("tools", "").split(",")}
    assert not {"Edit", "Write", "NotebookEdit"} & allowed, f"{name} lists a write tool"


@pytest.mark.parametrize("name", sorted(REVIEWERS))
def test_reviewer_pitfalls_exist(name):
    text = (AGENTS_DIR / f"{name}.md").read_text(encoding="utf-8")
    section = text.split("## Pitfalls you check", 1)[1].split("\n## ", 1)[0]
    named = re.findall(r"^- (.+)$", section, re.MULTILINE)
    assert named, f"{name} names no pitfalls"
    missing = set(named) - set(headings(PITFALLS, "###"))
    assert not missing, f"{name} names pitfalls not in docs/pitfalls.md: {missing}"


@pytest.mark.parametrize("category", CATEGORIES, ids=lambda p: p.name)
def test_local_agents_md(category):
    path = category / "AGENTS.md"
    assert path.exists(), f"{relative(category)} has no AGENTS.md"
    assert headings(path, "##") == LOCAL_HEADINGS
    assert n_lines(path) <= 40, f"{relative(path)} is over 40 lines"


def test_who_to_call_table_matches_files():
    text = (ROOT / "AGENTS.md").read_text(encoding="utf-8")
    listed = set(re.findall(r"^\| `([a-z-]+)` \|", text, re.MULTILINE))
    assert listed == SKILLS | REVIEWERS


# Commands `uv run` can start in this repo. jupytext is installed, but running notebooks
# with it needs nbconvert, which is not; `dskit run` does that job.
RUNNABLE = {"poe", "dskit", "python", "pytest", "ruff", "streamlit", "jupyter"}


@pytest.mark.parametrize(
    "path",
    guidance_files()
    + [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
    + pointer_files(),
    ids=relative,
)
def test_references_exist(path):
    text = path.read_text(encoding="utf-8")
    pyproject = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    poe_tasks = set(pyproject["tool"]["poe"]["tasks"])

    # Commands
    for task in re.findall(r"uv run poe ([a-z-]+)", text):
        assert task in poe_tasks, f"{relative(path)}: no poe task {task!r}"
    for command in re.findall(r"uv run dskit ([a-z]+)", text):
        assert command in {"new", "list", "find", "run", "status", "doctor"}, (
            f"{relative(path)}: no dskit command {command!r}"
        )
    for tool in re.findall(r"uv run (?:--[a-z-]+ \S+ )*([a-z][\w-]*)", text):
        assert tool in RUNNABLE, f"{relative(path)}: `uv run {tool}` is not a command this repo has"

    # Backticked templates, paths, and dskit names
    templates = set(cli.available())
    for token in re.findall(r"`([^`\s]+)`", text):
        if "<" in token or "*" in token:
            continue
        if re.fullmatch(r"\d\d-[a-z-]+/[a-z_]+", token):
            assert token in templates, f"{relative(path)}: no template {token!r}"
        elif token.startswith(PATH_PREFIXES) and not token.startswith(LOCAL_ONLY):
            assert (ROOT / token).exists(), f"{relative(path)}: no path {token!r}"
        elif token.startswith("dskit."):
            assert dskit_name_exists(token), f"{relative(path)}: no dskit name {token!r}"

    # Markdown links and their anchors
    for target in re.findall(r"\]\(([^)\s]+)\)", text):
        if target.startswith("http"):
            continue
        file, _, anchor = target.partition("#")
        linked = (path.parent / file).resolve() if file else path
        assert linked.exists(), f"{relative(path)}: broken link {target!r}"
        if anchor:
            linked_headings = re.findall(r"^#+ (.+)$", linked.read_text("utf-8"), re.MULTILINE)
            anchors = {slug(heading) for heading in linked_headings}
            assert anchor in anchors, f"{relative(path)}: no anchor {target!r}"


def dskit_name_exists(dotted: str) -> bool:
    """True if ``dskit.a.b`` imports, or ``dskit.a.b.name`` is a real attribute of it.

    A module that needs an optional library that is not installed is read as text instead:
    the name must then be defined at the top level of that file.
    """
    parts = dotted.split("(")[0].rstrip(".").split(".")
    for cut in range(len(parts), 0, -1):
        try:
            found = importlib.import_module(".".join(parts[:cut]))
        except ModuleNotFoundError as exc:
            if exc.name and exc.name.startswith("dskit"):
                continue  # not a module; try a shorter prefix
            return _defined_in_source(parts[:cut], parts[cut:])
        for attr in parts[cut:]:
            if not hasattr(found, attr):
                return False
            found = getattr(found, attr)
        return True
    return False


def _defined_in_source(module: list[str], rest: list[str]) -> bool:
    """True if the module file exists and, when ``rest`` is given, defines ``rest[0]``."""
    base = ROOT.joinpath("src", *module)
    path = base / "__init__.py" if base.is_dir() else base.with_suffix(".py")
    if not rest:
        return path.exists()
    code = path.read_text(encoding="utf-8")
    return (
        re.search(rf"^(?:def|class) {rest[0]}\b|^{rest[0]}\s*[:=]", code, re.MULTILINE) is not None
    )
