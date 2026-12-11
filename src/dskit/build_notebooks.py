"""Turn every notebook .py file into an .ipynb, run it on the full data, and save it.

Usage:
    uv run poe build                      # all notebooks, full data
    uv run poe build --only 03-regression --fast

Each finished notebook is saved next to its source (``notebook.py`` becomes
``notebook.ipynb``). Any output with a local file path or a warning fails the build.

The build sets ``DSKIT_BUILD=1``. Only then do the fine-tuning examples write their
tracked ``metrics.json``, so test runs never change it.
"""

from __future__ import annotations

import argparse
import os
import re
import sys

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

    os.environ["DSKIT_BUILD"] = "1"  # the kernels inherit it; see the module docstring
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
        # The time limit is per cell. Fine-tuning on a CPU can take over an hour.
        result = nbrun.execute(source, fast=args.fast, timeout=3 * 3600)
        scrub_metadata(result.notebook)
        text = nbformat.writes(result.notebook)
        if result.warnings:
            problems.append(f"{relative}: warnings\n    " + "\n    ".join(result.warnings))
        if LOCAL_PATH.search(text):
            problems.append(f"{relative}: output contains a local path")
        target = source.with_suffix(".ipynb")
        target.write_text(text, encoding="utf-8", newline="\n")
        print(f"  wrote {target.relative_to(settings.ROOT).as_posix()} in {result.seconds:.0f}s")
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
