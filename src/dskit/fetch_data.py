"""Download every dataset that can be downloaded into data/raw/ (``uv run poe fetch``).

Options:
    --only NAME [NAME ...]   fetch only these datasets
    --refresh                download again even if you already have a copy
    --write-samples          also rebuild the shared samples in data/sample/
"""

from __future__ import annotations

import argparse
import sys

from dskit.data import loaders, registry
from dskit.data.samples import make_sample


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("--only", nargs="+", default=None)
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--write-samples", action="store_true")
    args = parser.parse_args()

    failures = []
    for name in args.only or registry.names():
        dataset = registry.get(name)
        if name not in loaders.FETCHERS:
            print(f"skip   {name:22s} local-only: {dataset.how_to_get()}")
            continue
        if dataset.is_cached() and not args.refresh:
            print(f"cached {name}")
        else:
            try:
                data = loaders.fetch(name)
                if getattr(data, "attrs", {}).get("fallback"):
                    raise loaders.DataUnavailable(
                        "Only substitute data was available. Nothing was saved. Retry the fetch."
                    )
                print(f"done   {name}")
            except Exception as exc:  # noqa: BLE001 - one failure should not stop the rest
                failures.append(name)
                print(f"FAILED {name}: {type(exc).__name__}: {exc}")
                continue
        if args.write_samples and dataset.commit_sample:
            path = loaders.write_sample(
                name, make_sample(name, loaders.load_dataset(name, fast=False))
            )
            print(f"       sample written to {path.relative_to(path.parents[2])}")
    if failures:
        print(f"\n{len(failures)} dataset(s) failed: {', '.join(failures)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
