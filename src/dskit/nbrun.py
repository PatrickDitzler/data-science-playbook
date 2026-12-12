"""Run notebooks stored as jupytext .py files. The notebook tests and build script use it."""

from __future__ import annotations

import ast
import asyncio
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path

from dskit import extras, settings

#: a notebook that needs a downloaded model declares it with a line such as
#: ``# dskit: network hf-model=distilbert-base-uncased`` (one line per model)
NETWORK_RE = re.compile(r"^#\s*dskit:\s*network(?:\s+hf-model=(\S+))?", re.MULTILINE)
WARNING_RE = re.compile(r"\b\w*Warning\b")
CONFIG_RE = re.compile(r"^CONFIG\s*=", re.MULTILINE)
#: an environment variable ``DSKIT_SET_<KEY>`` changes ``CONFIG["<KEY>"]``
#: in ``dskit run``
SET_PREFIX = "DSKIT_SET_"


def notebook_sources(root: Path | None = None) -> list[Path]:
    """Return every template and example notebook source, always in the same order."""
    root = root or settings.ROOT
    found = sorted((root / "templates").glob("*/*.py")) + sorted(
        (root / "examples").glob("*/*/notebook.py")
    )
    found = [path for path in found if not path.name.startswith("_")]
    # Fine-tuning runs first: the movie-review example quotes its saved metrics.json.
    return sorted(found, key=lambda path: "10-model-finetuning" not in path.as_posix())


def missing_optional(source: Path) -> list[str]:
    """Return the extras (see ``dskit.extras``) that ``source`` uses but are not installed."""
    return sorted(extra for extra in extras.extras_used(source) if not extras.installed(extra))


def network_models(source: Path) -> list[str] | None:
    """Return the models a notebook marked ``network`` needs, or ``None`` if it has no mark."""
    found = NETWORK_RE.findall(source.read_text(encoding="utf-8"))
    if not found:
        return None
    return [model for model in found if model]


def hf_model_cached(model_id: str) -> bool:
    """Return True when ``model_id`` is already in the local Hugging Face cache."""
    try:
        from huggingface_hub import scan_cache_dir
    except ImportError:
        return False
    try:
        return any(repo.repo_id == model_id for repo in scan_cache_dir().repos)
    except Exception:  # noqa: BLE001 - no cache directory yet, or unreadable
        return False


def missing_network_models(source: Path) -> list[str]:
    """Return the models a ``network`` notebook needs that are not downloaded (empty if none)."""
    models = network_models(source) or []
    return [model for model in models if not hf_model_cached(model)]


def parse_value(text: str):
    """Return a Python value if ``text`` is one (``0.2``, ``True``, ``[1, 2]``), else the text."""
    try:
        return ast.literal_eval(text)
    except (ValueError, SyntaxError):
        return text


def parse_overrides(pairs: list[str] | None = None, environ=None) -> dict:
    """Return CONFIG changes from ``DSKIT_SET_<KEY>`` variables and ``KEY=VALUE`` pairs.

    A ``KEY=VALUE`` pair wins over a variable for the same key.
    """
    environ = os.environ if environ is None else environ
    found = {
        key.removeprefix(SET_PREFIX): parse_value(value)
        for key, value in sorted(environ.items())
        if key.startswith(SET_PREFIX) and key != SET_PREFIX
    }
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep or not key.strip():
            raise SystemExit(f"--set needs KEY=VALUE, such as --set TEST_SIZE=0.2. Got {pair!r}.")
        found[key.strip()] = parse_value(value.strip())
    return found


def add_overrides(notebook, overrides: dict) -> None:
    """Insert one cell after the CONFIG cell that applies ``overrides`` and prints them."""
    import nbformat

    if not overrides:
        return
    index = next(
        (
            i
            for i, cell in enumerate(notebook.cells)
            if cell.cell_type == "code" and CONFIG_RE.search(cell.source)
        ),
        None,
    )
    if index is None:
        raise SystemExit(
            "This notebook has no CONFIG cell, so --set and DSKIT_SET_ cannot change it. "
            "Edit its settings in the file instead."
        )
    code = "\n".join([
        "# Added by dskit run (--set or DSKIT_SET_<KEY>). It changes CONFIG for this run only.",
        f"_changes = {overrides!r}",
        "_unknown = sorted(set(_changes) - set(CONFIG))",
        "if _unknown:",
        '    raise KeyError(f"CONFIG has no key {_unknown}. Check the spelling.")',
        "CONFIG.update(_changes)",
        'print("CONFIG changed for this run:", _changes)',
    ])  # fmt: skip
    notebook.cells.insert(index + 1, nbformat.v4.new_code_cell(code))


@dataclass
class RunResult:
    """A notebook after its run, how many seconds the run took, and any warning lines."""

    notebook: object
    seconds: float
    warnings: list[str]


def execute(
    source: Path,
    *,
    fast: bool,
    timeout: int = 600,
    overrides: dict | None = None,
    build_dir: Path | None = None,
    strict: bool = False,
    output_dir: Path | None = None,
) -> RunResult:
    """Turn ``source`` into a notebook, run it in its own folder, and return a RunResult.

    ``overrides`` (see :func:`parse_overrides`) change CONFIG values for this run only.
    """
    import jupytext
    from nbclient import NotebookClient

    notebook = jupytext.read(source)
    add_overrides(notebook, overrides or {})
    notebook.metadata["kernelspec"] = {
        "name": "python3",
        "display_name": "Python 3",
        "language": "python",
    }
    notebook.metadata.pop("jupytext", None)
    if sys.platform == "win32":
        # pyzmq cannot use the default Windows event loop and warns about it.
        # This one works.
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    # Only the kernel gets these settings. A later project run must not inherit build mode.
    env = dict(
        os.environ,
        DSKIT_FAST="1" if fast else "0",
        MPLBACKEND="module://matplotlib_inline.backend_inline",
        DSKIT_BUILD="0",
    )
    if strict:
        env["DSKIT_STRICT"] = "1"
    if output_dir is not None:
        env["DSKIT_OUTPUT_DIR"] = str(output_dir)
    if build_dir is not None and not fast:
        env.update(DSKIT_BUILD="1", DSKIT_BUILD_DIR=str(build_dir), DSKIT_STRICT="1")
    start = time.perf_counter()
    for attempt in range(2):
        client = NotebookClient(
            notebook,
            kernel_name="python3",
            timeout=timeout,
            resources={"metadata": {"path": str(source.parent)}},
            # The kernel talks to this process on localhost only.
            # Its notice about unencrypted TCP is noise here,
            # so show only kernel log errors.
            extra_arguments=["--IPKernelApp.log_level=ERROR"],
        )
        try:
            client.execute(env=env)
            break
        except RuntimeError as exc:
            # On a busy Windows machine a kernel sometimes dies while starting. That
            # happens before any cell runs, so starting a fresh kernel once is safe.
            if attempt or "Kernel died before replying" not in str(exc):
                raise
    seconds = time.perf_counter() - start
    return RunResult(notebook, seconds, find_warnings(notebook))


def find_warnings(notebook) -> list[str]:
    """Return the lines of error output (stderr) that mention a Python warning."""
    found = []
    for i, cell in enumerate(notebook.cells):
        for output in cell.get("outputs", []):
            if output.get("output_type") == "stream" and output.get("name") == "stderr":
                for line in output.get("text", "").splitlines():
                    if WARNING_RE.search(line):
                        found.append(f"cell {i}: {line.strip()}")
    return found
