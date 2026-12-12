"""Turn every notebook .py file into an .ipynb, run it on the full data, and save it.

Usage:
    uv run poe build                      # all notebooks, full data
    uv run poe build --only 03-regression --fast

Each successful full run is saved next to its source (``notebook.py`` becomes
``notebook.ipynb``). Any output with a local file path or a warning fails the build.

The build sets ``DSKIT_BUILD=1``. Only then do the fine-tuning examples write their
tracked ``metrics.json``, so test runs never change it.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import nbformat

from dskit import nbrun, settings

# [r] and [D] keep this pattern from matching its own source in tests/test_scrub.py.
LOCAL_PATH = re.compile(
    r"[A-Za-z]:[\\/]{1,2}(?:Users|Documents)|/home/\w+|/Use[r]s/\w+|App[D]ata", re.IGNORECASE
)


def scrub_metadata(notebook) -> None:
    """Remove run times and local details from a notebook's metadata, so diffs stay small."""
    notebook.metadata = {
        "kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
        "language_info": {"name": "python"},
    }
    for cell in notebook.cells:
        cell.metadata.pop("execution", None)
        for output in cell.get("outputs", []):
            output.get("metadata", {}).pop("execution", None)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        "--only", default="", help="build only notebooks whose path contains this text"
    )
    parser.add_argument(
        "--fast", action="store_true", help="build in FAST mode (DSKIT_FAST=1) to check it runs"
    )
    args = parser.parse_args(argv)

    problems = []
    matched = 0
    for source in nbrun.notebook_sources():
        relative = source.relative_to(settings.ROOT).as_posix()
        if args.only not in relative:
            continue
        matched += 1
        missing = nbrun.missing_optional(source)
        if missing:
            problems.append(f"{relative}: extra not installed {missing}")
            continue
        print(f"building {relative} ...", flush=True)
        # Stage both files on the same disk so each replacement is atomic.
        with TemporaryDirectory(dir=source.parent) as directory:
            stage = Path(directory)
            result = nbrun.execute(source, fast=args.fast, timeout=3 * 3600, build_dir=stage)
            scrub_metadata(result.notebook)
            text = nbformat.writes(result.notebook)
            metrics = stage / "metrics.json"
            errors = list(result.warnings)
            if LOCAL_PATH.search(text) or (
                metrics.exists() and LOCAL_PATH.search(metrics.read_text(encoding="utf-8"))
            ):
                errors.append("output contains a local path")
            if errors:
                problems.append(f"{relative}: " + "\n    ".join(errors))
                continue
            if args.fast:
                print("  checked in FAST mode. No results published.")
                continue
            target = source.with_suffix(".ipynb")
            staged = stage / target.name
            staged.write_text(text, encoding="utf-8", newline="\n")
            staged.replace(target)
            if metrics.exists():
                metrics.replace(source.parent / metrics.name)
            print(
                f"  wrote {target.relative_to(settings.ROOT).as_posix()} in {result.seconds:.0f}s"
            )
    if not matched:
        problems.append(
            f"no notebook path contains {args.only!r}, so nothing was built. Check the "
            "spelling against the folder names in templates/ and examples/."
        )
    for problem in problems:
        print("PROBLEM", problem)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
