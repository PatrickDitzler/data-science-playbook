"""The main folder stays small: only the files and folders listed here are tracked at the top."""

from __future__ import annotations

import shutil
import subprocess

import pytest

from dskit import settings

VISIBLE = {
    "README.md",
    "LICENSE",
    "AGENTS.md",
    "pyproject.toml",
    "uv.lock",
    "setup.sh",
    "setup.ps1",
    "ai",
    "app",
    "cloud",
    "data",
    "docs",
    "examples",
    "src",
    "templates",
    "tests",
}
#: hidden entries stay only where a tool needs them at the top
HIDDEN = {
    ".gitignore": "git reads the ignore rules for the whole repo from here",
    ".gitattributes": "git reads line-ending rules for the whole repo from here",
    ".github": "GitHub runs the CI workflows from .github/workflows",
    ".python-version": "uv installs and pins this Python version from here",
    ".agents": "several AI tools list skills from .agents/skills (docs/ai-tools.md)",
    ".claude": "one AI tool lists skills and agents only from .claude (docs/ai-tools.md)",
}


def tracked_top_level() -> set[str]:
    if shutil.which("git") is None or not (settings.ROOT / ".git").exists():
        pytest.skip("not a git checkout")
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=settings.ROOT, capture_output=True, check=True
    ).stdout.decode("utf-8")
    return {path.split("/", 1)[0] for path in listing.split("\0") if path}


def test_root_holds_only_the_allowed_entries():
    extra = tracked_top_level() - VISIBLE - set(HIDDEN)
    assert not extra, f"new entries in the main folder: {sorted(extra)}. Move them into a folder."
