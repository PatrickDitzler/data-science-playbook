"""Copy your own files for the datasets that cannot be downloaded into data/raw/.

Usage:
    uv run poe import-data --from "<folder with your files>"

It searches the folder by file name (``local_file`` in datasets.toml).
It checks each match has the expected columns before using it. It never changes
the folder you give it, and git ignores data/raw/, so these files never reach the repo.
Datasets with ``commit_sample = true`` also get their shared sample rebuilt.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dskit.data import loaders, registry, synthetic
from dskit.data.samples import make_sample


def expected_columns(name: str) -> set[str]:
    """Return the columns (or table names) a file for dataset ``name`` should have."""
    stand_in = synthetic.make(name, n=20)
    if isinstance(stand_in, dict):
        return set(stand_in)  # table names, since multi-table data has no columns
    return set(stand_in.columns)


def find(folder: Path, name: str) -> Path | None:
    """Return the first file in ``folder`` with the right name and columns, or None."""
    dataset = registry.get(name)
    expected = expected_columns(name)
    for path in sorted(folder.rglob(dataset.local_file)):
        try:
            data = loaders.LOCAL_READERS[name](path)
        except Exception:  # noqa: BLE001, S112 - cannot read this file, so try the next
            continue
        found = set(data) if isinstance(data, dict) else set(data.columns)
        if expected <= found or len(expected & found) >= 0.8 * len(expected):
            return path
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--from", dest="folder", required=True, type=Path, help="folder holding your own copies"
    )
    parser.add_argument("--only", nargs="+", default=None)
    args = parser.parse_args(argv)
    if not args.folder.is_dir():
        parser.error(f"{args.folder} is not a folder")

    missing = []
    for name in args.only or registry.names():
        dataset = registry.get(name)
        if not dataset.local_file or name not in loaders.LOCAL_READERS:
            if args.only:
                print(
                    f"skipped {name}: it is not read from your own files, so there is "
                    f"nothing to import. To get it: {dataset.how_to_get()}"
                )
            continue
        if dataset.kind != "local" and dataset.is_cached():
            print(f"cached {name} (downloaded copy already present)")
            continue
        path = find(args.folder, name)
        if path is None:
            missing.append(name)
            print(
                f"MISSING {name}: no {dataset.local_file} with the expected columns in that "
                "folder. Check the file name and its columns in docs/data-sources.md."
            )
            continue
        data = loaders.LOCAL_READERS[name](path)
        loaders.cache_dataset(name, data)
        print(f"import {name:20s} <- {path.name}")
        found = set(data) if isinstance(data, dict) else set(data.columns)
        absent = sorted(expected_columns(name) - found)
        if absent:
            print(
                f"       {path.name} has no {', '.join(absent)}, so a notebook that uses "
                "one of them will stop. Compare the file with docs/data-sources.md."
            )
        if dataset.commit_sample:
            loaders.write_sample(name, make_sample(name, data))
            print(f"       sample refreshed for {name}")
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main())
