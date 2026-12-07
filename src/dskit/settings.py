"""Settings shared by every notebook, template, and script.

FAST mode (``DSKIT_FAST=1``) makes a notebook run in seconds. It uses small samples
or stand-in data, keeps fewer rows, and trains for less time. STRICT mode
(``DSKIT_STRICT=1``) makes the data loader stop with an error when real data is
missing, instead of quietly using stand-in data.

Two folders can move without editing any file. ``DSKIT_DATA_DIR`` is where data lives
(default: ``data/``). ``DSKIT_OUTPUT_DIR`` is where results and trained models go
(default: ``outputs/`` inside the data folder). Relative paths count from the repository
root. Point both at a mounted disk to run on another machine.
"""

from __future__ import annotations

import os
from pathlib import Path


def _flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in {"1", "true", "yes", "on"}


def _find_root() -> Path:
    override = os.environ.get("DSKIT_ROOT")
    if override:
        return Path(override).resolve()
    here = Path(__file__).resolve()
    for parent in [here, *here.parents]:
        if (parent / "pyproject.toml").exists() and (parent / "src" / "dskit").exists():
            return parent
    cwd = Path.cwd().resolve()
    for parent in [cwd, *cwd.parents]:
        if (parent / "data").is_dir() and (parent / "pyproject.toml").exists():
            return parent
    return cwd


def _folder(name: str, default: Path) -> Path:
    """Return the folder in environment variable ``name``, or ``default``."""
    value = os.environ.get(name, "").strip()
    if not value:
        return default
    path = Path(value).expanduser()
    return path if path.is_absolute() else ROOT / path


FAST: bool = _flag("DSKIT_FAST")
STRICT: bool = _flag("DSKIT_STRICT")
SEED: int = 42

ROOT: Path = _find_root()
DATA_DIR: Path = _folder("DSKIT_DATA_DIR", ROOT / "data")
RAW_DIR: Path = DATA_DIR / "raw"
#: results and trained models; git ignores the default folder
OUTPUT_DIR: Path = _folder("DSKIT_OUTPUT_DIR", DATA_DIR / "outputs")
#: the small samples ship with the repository, so they never move
SAMPLE_DIR: Path = ROOT / "data" / "sample"

#: most rows kept from any dataset in FAST mode
MAX_ROWS: int = 2_000
#: rows in stand-in data
SYNTHETIC_ROWS: int = 1_000
#: cross-validation folds (how many parts the data is split into for testing)
CV_FOLDS: int = 2 if FAST else 5
#: epochs (full passes over the training data) for neural networks
EPOCHS: int = 2 if FAST else 30


def pick(fast_value, full_value):
    """Return ``fast_value`` in FAST mode, otherwise ``full_value``."""
    return fast_value if FAST else full_value
