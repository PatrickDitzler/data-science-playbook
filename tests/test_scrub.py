"""Guard rails: no local paths, no details of the computer the outputs were made on, no
oversized or banned files, and one kernel name everywhere.

A local, git-ignored `tests/private_terms.txt` can list more terms to block, one per line.
`#` starts a comment, and `re:` starts a regular expression. Without the file, that check
is skipped.
"""

from __future__ import annotations

import json
import re
import subprocess
import tomllib
from functools import cache
from pathlib import Path

import pytest

from dskit import settings

ROOT = settings.ROOT
MAX_BYTES = 5 * 1024 * 1024
PRIVATE_TERMS = ROOT / "tests" / "private_terms.txt"

#: local paths. The brackets stop this file matching itself.
GENERIC = [r"C:[\\/]+Users[\\/]", r"[/]Users[/]", r"App[D]ata", r"anacond[a]3"]
GENERIC_RE = re.compile("|".join(GENERIC), re.IGNORECASE)
_AUTHOR = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
OWNER_RE = re.compile(re.escape(_AUTHOR["authors"][0]["name"].split()[-1]), re.IGNORECASE)
OWNER_ALLOWED = {"README.md", "LICENSE", "pyproject.toml"}
#: details of one computer: hardware names, its core and thread counts, first-person notes
MACHINE = [
    r"\bRTX\s?\d{4}", r"GeForc[e]", r"Ryze[n]", r"Intel\(R\)", r"Intel Cor[e]\b", r"Xeo[n]\b",
    r"this machin[e]", r"my machin[e]", r"my lapto[p]", r"\d+ logical core[s]", r"\d+ torch thread[s]",
]  # fmt: skip
MACHINE_RE = re.compile("|".join(MACHINE), re.IGNORECASE)
BANNED_SUFFIXES = {
    ".h5", ".keras", ".pkl", ".pickle", ".joblib", ".dill", ".onnx", ".weights",
    ".pdf", ".docx", ".doc", ".pptx", ".sav", ".mp4", ".zip", ".rmd", ".qmd", ".r", ".safetensors", ".bin",
    ".xlsx", ".xls", ".parquet", ".npz", ".feather",
}  # fmt: skip
#: text files that may not be UTF-8 (a CSV saved by Excel, say). They are read as Latin-1.
TEXT_SUFFIXES = {".csv", ".txt", ".md", ".py", ".toml", ".json", ".yml", ".yaml", ".tsv"}
BANNED_PARTS = {".idea", ".ipynb_checkpoints", ".venv", "__pycache__", ".DS_Store"}


def _private_re() -> re.Pattern | None:
    """The local terms as one pattern. A space in a plain term matches any whitespace."""
    if not PRIVATE_TERMS.exists():
        return None
    lines = PRIVATE_TERMS.read_text(encoding="utf-8").splitlines()
    terms = [t.strip() for t in lines if t.strip() and not t.lstrip().startswith("#")]
    if not terms:
        return None
    pattern = "|".join(
        t[3:] if t.startswith("re:") else r"\s+".join(map(re.escape, t.split())) for t in terms
    )
    return re.compile(pattern, re.IGNORECASE)


PRIVATE_RE = _private_re()


@cache
def repo_files() -> list[Path]:
    """Tracked plus untracked-but-not-ignored files."""
    out = subprocess.run(
        ["git", "ls-files", "-co", "--exclude-standard", "-z"],
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout.decode("utf-8")
    return [ROOT / p for p in out.split("\0") if p and (ROOT / p).exists()]


def _text(path: Path) -> str | None:
    """The file as text. Binary files (images and the like) give None."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        if path.suffix.lower() in TEXT_SUFFIXES:
            return path.read_bytes().decode("latin-1")
        return None
    except OSError:
        return None


def _owner_allowed(rel: str) -> bool:
    return rel in OWNER_ALLOWED or (rel.startswith("app/pages/") and "About" in rel)


def _strings(value, key: str = ""):
    """Every string inside a notebook, skipping base64 images (random bytes match short words)."""
    if key.startswith("image/") and key != "image/svg+xml":
        return
    if isinstance(value, str):
        yield value
    elif isinstance(value, list) and all(isinstance(v, str) for v in value):
        yield "".join(value)
    elif isinstance(value, list):
        for item in value:
            yield from _strings(item)
    elif isinstance(value, dict):
        for k, v in value.items():
            yield k
            yield from _strings(v, k)


def _notebook_text(text: str) -> str:
    """All text in an .ipynb: sources, every output and every metadata field."""
    return "\n".join(_strings(json.loads(text)))


def _readable(path: Path) -> str | None:
    text = _text(path)
    if text is not None and path.suffix == ".ipynb":
        text = _notebook_text(text)
    return text


@cache
def tree_texts() -> list[tuple[str, str]]:
    """(label, text) for every file name and file body in today's tree."""
    found = []
    for path in repo_files():
        rel = path.relative_to(ROOT).as_posix()
        found.append((f"{rel} (file name)", rel))
        text = _readable(path)
        if text is not None:
            found.append((rel, text))
    return found


@cache
def history_texts() -> list[tuple[str, str]]:
    """(label, text) for commit messages and authors, and every file version ever committed.

    CI checks out the full history (fetch-depth 0) so this sees every commit there too.
    """
    log = subprocess.run(
        ["git", "log", "--all", "--format=%an%n%ae%n%cn%n%ce%n%B"],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
    )
    objects = subprocess.run(
        ["git", "rev-list", "--all", "--objects"],
        check=False,
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if log.returncode != 0 or objects.returncode != 0:
        pytest.skip("no git history")
    found = [("commit messages and authors", log.stdout)]
    wanted = []
    for line in objects.stdout.splitlines():
        sha, _, name = line.partition(" ")
        if name:
            found.append((f"{name} (file name in history)", name))
        if name and Path(name).suffix.lower() in TEXT_SUFFIXES | {".ipynb"}:
            wanted.append((sha, name))
    # One git process reads every blob, which is much faster than one process per blob.
    batch = subprocess.run(
        ["git", "cat-file", "--batch"],
        input="\n".join(sha for sha, _ in wanted).encode() + b"\n",
        cwd=ROOT,
        capture_output=True,
        check=True,
    ).stdout
    pos = 0
    for sha, name in wanted:
        header_end = batch.index(b"\n", pos)
        size = int(batch[pos:header_end].split()[2])
        body = batch[header_end + 1 : header_end + 1 + size].decode("utf-8", errors="replace")
        pos = header_end + 1 + size + 1
        if name.endswith(".ipynb"):
            try:
                body = _notebook_text(body)
            except ValueError:
                pass
        found.append((f"{name} ({sha[:8]})", body))
    return found


def _find(pattern: re.Pattern, texts) -> list[str]:
    """``label:line: match`` for every match. A match may span lines."""
    hits = []
    for label, body in texts:
        for match in pattern.finditer(body):
            lineno = body.count("\n", 0, match.start()) + 1
            hits.append(f"{label}:{lineno}: {match.group(0)!r}")
    return sorted(set(hits))


def test_no_forbidden_strings():
    problems = _find(GENERIC_RE, tree_texts())
    for label, body in tree_texts():
        rel = label.removesuffix(" (file name)")
        if OWNER_RE.search(body) and not _owner_allowed(rel):
            problems.append(f"{label}: owner name outside the allowed files")
    assert not problems, "forbidden strings found:\n" + "\n".join(problems)


def test_no_machine_details():
    """Text and notebook outputs say "a CPU" or "a GPU", never which one. Datasets are skipped."""
    hits = []
    for label, body in tree_texts():
        if label.startswith("data/"):
            continue
        hits += _find(MACHINE_RE, [(label, body)])
    assert not hits, "details of one computer found:\n" + "\n".join(hits)


def test_history_has_no_forbidden_strings():
    """Every file version and commit message ever committed, not only today's tree."""
    hits = _find(GENERIC_RE, history_texts())
    assert not hits, "forbidden strings in history:\n" + "\n".join(hits)


def test_no_private_terms():
    """Today's tree, every commit message and every file version in history."""
    if PRIVATE_RE is None:
        pytest.skip("no local private terms file; skipping the private-terms check")
    hits = _find(PRIVATE_RE, tree_texts()) + _find(PRIVATE_RE, history_texts())
    assert not hits, "private terms found:\n" + "\n".join(hits)


def test_no_large_or_banned_files():
    problems = []
    for path in repo_files():
        rel = path.relative_to(ROOT).as_posix()
        if path.stat().st_size > MAX_BYTES:
            problems.append(f"{rel}: larger than 5 MB")
        if path.suffix.lower() in BANNED_SUFFIXES:
            problems.append(f"{rel}: banned file type")
        if BANNED_PARTS & set(Path(rel).parts):
            problems.append(f"{rel}: banned folder or file")
        if rel.startswith(("data/raw/", "data/processed/")):
            problems.append(f"{rel}: raw data must not be committed")
    assert not problems, "\n".join(problems)


#: the long dash, and an en dash with spaces around it used the same way
DASH_RE = re.compile(f"{chr(0x2014)}| {chr(0x2013)} ")


def test_no_em_dashes():
    """Plain writing uses full stops and commas, not long dashes.

    Notebooks are read in full, HTML outputs included. Files under data/ are skipped: they
    are datasets (the LEGO set names use long dashes), and nobody edits what people wrote.
    """
    problems = []
    for path in repo_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("data/"):
            continue
        text = _text(path)
        if text is None:
            continue
        body = _notebook_text(text) if path.suffix == ".ipynb" else text
        for lineno, line in enumerate(body.splitlines(), 1):
            if DASH_RE.search(line):
                problems.append(f"{rel}:{lineno}: {line.strip()[:80]}")
    assert not problems, "long dashes found (use a full stop or comma):\n" + "\n".join(problems)


def test_kernelspec_is_python3():
    bad = []
    for path in repo_files():
        if path.suffix == ".ipynb":
            nb = json.loads(path.read_text(encoding="utf-8"))
            name = nb.get("metadata", {}).get("kernelspec", {}).get("name")
            if name != "python3":
                bad.append(f"{path.relative_to(ROOT).as_posix()}: kernelspec {name!r}")
    assert not bad, "\n".join(bad)


def test_local_datasets_not_committed():
    """Only datasets with commit_sample = true may have files under data/sample."""
    from dskit.data import registry

    allowed = {n for n in registry.names() if registry.get(n).commit_sample}
    bad = []
    for path in repo_files():
        rel = path.relative_to(ROOT).as_posix()
        if rel.startswith("data/sample/"):
            name = Path(rel).parts[2].removesuffix(".csv")
            if name not in allowed:
                bad.append(rel)
    assert not bad, "samples for non-redistributable datasets:\n" + "\n".join(bad)
