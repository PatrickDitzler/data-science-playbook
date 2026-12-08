"""The two setup scripts offer the same options and end with the same next steps."""

from __future__ import annotations

import re

from dskit import settings


def _read(name: str) -> str:
    return (settings.ROOT / name).read_text(encoding="utf-8")


def _ending(text: str) -> list[str]:
    """The closing message, from "Setup finished." to the last next step."""
    start = text.index("Setup finished.")
    lines = text[start:].splitlines()
    end = lines.index("  3. uv run poe doctor    check the setup again at any time") + 1
    return [line.rstrip() for line in lines[:end]]


def test_both_scripts_end_with_the_same_next_steps():
    assert _ending(_read("setup.sh")) == _ending(_read("setup.ps1"))


def test_both_scripts_take_full_and_gpu():
    for name in ("setup.sh", "setup.ps1"):
        text = _read(name)
        assert "--full" in text and "--gpu" in text, name


def test_gpu_option_points_to_the_install_page_not_one_build():
    """No GPU wheel index is baked in: PyTorch's own page picks the build for each GPU."""
    for name in ("setup.sh", "setup.ps1"):
        text = _read(name)
        assert "pytorch.org/get-started/locally" in text, name
        assert not re.search(r"download\.pytorch\.org/whl/\w+", text), name
