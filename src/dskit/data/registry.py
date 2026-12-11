"""Read the dataset list in ``datasets.toml`` and report which ones you have locally."""

from __future__ import annotations

import importlib.util
import tomllib
from dataclasses import dataclass
from functools import cache
from pathlib import Path

from dskit import extras, settings

REGISTRY_FILE = Path(__file__).with_name("datasets.toml")
KINDS = {"library", "url", "local"}
RETURNS = {"frame", "tables", "arrays"}
# Downloads that need a library the standard install leaves out: dataset -> (library, extra).
FETCH_NEEDS = {"imdb_reviews": ("datasets", "transformers")}


@dataclass(frozen=True)
class Dataset:
    name: str
    kind: str
    source: str
    license: str
    commit_sample: bool
    returns: str
    description: str = ""
    local_file: str | None = None

    @property
    def raw_path(self) -> Path:
        """Return where the downloaded copy goes in ``data/raw``. A folder for multi-table data."""
        suffix = {"frame": ".parquet", "tables": "", "arrays": ".npz"}[self.returns]
        return settings.RAW_DIR / f"{self.name}{suffix}"

    @property
    def sample_path(self) -> Path:
        """Return where the shared sample goes in ``data/sample``. A folder for multi-table data."""
        suffix = ".csv" if self.returns == "frame" else ""
        return settings.SAMPLE_DIR / f"{self.name}{suffix}"

    def is_cached(self) -> bool:
        """Return True when the full data is already saved in ``data/raw``."""
        path = self.raw_path
        return path.is_dir() and any(path.iterdir()) if self.returns == "tables" else path.exists()

    def has_sample(self) -> bool:
        """Return True when a small shared sample is in ``data/sample``."""
        path = self.sample_path
        return path.is_dir() and any(path.iterdir()) if self.returns == "tables" else path.exists()

    def how_to_get(self) -> str:
        """Return one line saying how to get the full data."""
        if self.kind == "local":
            return (
                f"its license does not allow sharing, so bring your own {self.local_file} with "
                "the stand-in data's columns, then run uv run poe import-data --from <its folder>"
            )
        command = f"uv run poe fetch --only {self.name}"
        library, extra = FETCH_NEEDS.get(self.name, (None, None))
        if library and importlib.util.find_spec(library) is None:
            return f"{extras.install_command(extra)}, then {command}"
        return command


@cache
def _load() -> dict[str, Dataset]:
    with REGISTRY_FILE.open("rb") as file:
        raw = tomllib.load(file)
    return {name: Dataset(name=name, **fields) for name, fields in raw.items()}


def names() -> list[str]:
    """Return all registered dataset names, in file order."""
    return list(_load())


def get(name: str) -> Dataset:
    """Return one dataset by name. A typo gets an error that lists the real names."""
    datasets = _load()
    if name not in datasets:
        raise KeyError(
            f"Unknown dataset {name!r}: it is not in datasets.toml. "
            f"Use one of these names: {', '.join(datasets)}"
        )
    return datasets[name]
