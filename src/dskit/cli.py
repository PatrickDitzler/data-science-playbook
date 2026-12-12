"""Start and run projects from the playbook templates.

``dskit new <category>/<template> <name>`` copies a template and the decision brief into
``projects/<name>/``.
``projects/`` is git-ignored, so your work stays out of the playbook's history.
``dskit run <file>`` runs a notebook source and saves the result as ``.ipynb`` next to it.
``--set KEY=VALUE`` (repeatable) or an environment variable ``DSKIT_SET_<KEY>`` changes one
CONFIG value for that run, without editing the file.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from dskit import catalog, extras, settings

README = """# {name}

Started from `templates/{template}.py` in the data-science-playbook.

1. Fill in `decision_brief.md` with the person who owns the decision, before you open the data.
2. Read `templates/{category}/AGENTS.md` in the playbook and check that this template fits.
   For prediction, reserve the final test rows before exploring the training rows.
3. Edit the `CONFIG` cell at the top of `{file}`.
   Check every demo setting, especially file paths, column names, filters, and row limits.
   A relative data path starts in this folder.
4. Run `uv run dskit run {path}` from the playbook folder.
   This replaces `{stem}.ipynb` after a successful run.
   Keep edits in the source file and check `uv run dskit status {path}` before reporting.
   For prediction, settle your choices before running the final test.
5. Use `ai/skills/review-analysis.md` to check the notebook against the brief.
   Back up the project privately and check outputs for identifying details before sharing.

## Record what you found

- What question did you ask, and who needs the answer?
- Which file version, dates, people, and rows does it cover?
- Which rows or columns changed, how many, and why?
- What did you compare against, and which notebook cell supports each number?
- What is still uncertain, and what should the owner do next?
"""


def templates_dir() -> Path:
    """Return the folder that holds the templates."""
    return settings.ROOT / "templates"


def available() -> list[str]:
    """Return every template as ``<category>/<name>``, sorted."""
    return sorted(
        path.relative_to(templates_dir()).with_suffix("").as_posix()
        for path in templates_dir().glob("*/*.py")
    )


def projects_dir() -> Path:
    """Return where ``dskit new`` puts projects. Git ignores this folder."""
    return settings.ROOT / "projects"


#: where the docs say how to keep your own projects safe
OWN_WORK = "docs/templates.md#where-your-own-work-lives"


def brief() -> Path:
    """Return the decision brief that every new project starts with."""
    return templates_dir() / "decision_brief.md"


def _show(path: Path) -> str:
    """Return ``path`` relative to the playbook folder when it is inside it."""
    try:
        return path.resolve().relative_to(projects_dir().parent.resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _quoted(path: str) -> str:
    """Keep a path with spaces together in the printed command."""
    return f'"{path}"' if " " in path else path


def new(template: str, dest: str) -> Path:
    """Copy a template and return the new folder. A plain name goes into ``projects/``.

    A ``dest`` with a folder in it, such as ``work/my-project`` or ``./my-project``, is
    used as given.
    """
    template = template.replace("\\", "/")  # so the README names the template one way
    template = template.removesuffix(".py")
    source = templates_dir() / f"{template}.py"
    if template not in available():
        raise SystemExit(
            f"No template {template!r} exists. Use one of these:\n  " + "\n  ".join(available())
        )
    # Look at the text, not Path(dest).parts: that drops the "./" from "./name".
    target = Path(dest) if "/" in dest or "\\" in dest else projects_dir() / dest
    if target.exists() and (not target.is_dir() or any(target.iterdir())):
        raise SystemExit(
            f"{_show(target)} already exists and is not an empty folder. "
            "Pick another name to keep your work safe."
        )
    target.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target / source.name)
    if brief().exists():
        shutil.copy2(brief(), target / brief().name)
    readme = README.format(
        name=target.name,
        template=template,
        category=source.parent.name,
        file=source.name,
        path=_quoted(_show(target / source.name)),
        stem=source.stem,
    )
    (target / "README.md").write_text(readme, encoding="utf-8")
    return target


def _source(file: str) -> Path:
    source = Path(file).resolve()
    if not source.is_file() or source.suffix.lower() != ".py":
        raise SystemExit(
            f"Expected a notebook source file at {file!r}. Pass the path to the .py file."
        )
    return source


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _cell_digest(notebook) -> str:
    """Detect later edits, including output changes and injected CONFIG overrides."""
    contents = [
        (cell.cell_type, cell.source, cell.get("execution_count"), cell.get("outputs"))
        for cell in notebook.cells
    ]
    return hashlib.sha256(json.dumps(contents, sort_keys=True).encode()).hexdigest()


def status(file: str) -> None:
    """Check the saved project run for stale code and warnings without running any cells."""
    import nbformat

    from dskit import nbrun

    source = _source(file)
    target = source.with_suffix(".ipynb")
    if not target.is_file():
        raise SystemExit("No saved run. A FAST mode check writes only a .fast.ipynb file.")
    notebook = nbformat.read(target, as_version=4)
    record = notebook.metadata.get("dskit")
    if not isinstance(record, dict) or record.get("fast") is not False:
        raise SystemExit(
            "No standard project run recorded. Check the source and run with dskit run."
        )
    print(f"Saved {_show(target)} at {record.get('finished_utc', 'unknown time')}")
    if record.get("source_sha256") != _digest(source):
        raise SystemExit("The source changed after this run. Review the changes before using it.")
    if record.get("lock_sha256") != _digest(settings.ROOT / "uv.lock"):
        raise SystemExit("The library versions in uv.lock changed. Check the run environment.")
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    if (
        not code
        or any(cell.execution_count is None for cell in code)
        or any(out.output_type == "error" for cell in code for out in cell.outputs)
    ):
        raise SystemExit("The saved notebook has an error or unrun code. Check every cell.")
    warnings = nbrun.find_warnings(notebook)
    if warnings:
        raise SystemExit("Review the warnings before relying on this run.\n" + "\n".join(warnings))
    if record.get("cells_sha256") != _cell_digest(notebook):
        raise SystemExit("Notebook cells or outputs changed after execution. Check the saved run.")
    if record.get("override_keys"):
        print("Review CONFIG overrides in the notebook:", ", ".join(record["override_keys"]))
    print("Source and uv.lock match the saved run. The notebook cells are unchanged.")
    print("This does not verify the data, helper code, installed libraries, or conclusions.")


def run(
    file: str, timeout: int, settings_to_change: list[str] | None = None, *, fast: bool = False
) -> Path:
    """Run a project in its own folder, keeping practice output separate."""
    import nbformat

    from dskit import nbrun

    source = _source(file)
    if any(
        source.is_relative_to((settings.ROOT / folder).resolve())
        for folder in ("templates", "examples")
    ):
        raise SystemExit(
            "This is a published notebook. Use dskit new for a project copy or "
            "uv run poe build --only <name> to rebuild it."
        )
    missing = nbrun.missing_optional(source)
    blocked = [extras.no_build(extra) for extra in missing if extras.no_build(extra)]
    if blocked:
        raise SystemExit(blocked[0])
    if missing:
        raise SystemExit(
            f"This notebook needs the {', '.join(missing)} extra. Install it with: "
            f"uv sync --inexact --extra {' --extra '.join(missing)}"
        )
    overrides = nbrun.parse_overrides(settings_to_change)
    fast = fast or settings.FAST
    target = source.with_suffix(".fast.ipynb" if fast else ".ipynb")
    if (fast and target.with_suffix(".py").exists()) or (
        not fast and source.stem.endswith(".fast")
    ):
        raise SystemExit("The .fast name is reserved for FAST mode. Rename the .fast.py source.")
    output_dir = settings.OUTPUT_DIR
    if source.is_relative_to(projects_dir().resolve()) and not os.getenv("DSKIT_OUTPUT_DIR"):
        output_dir = output_dir / "projects" / source.parent.relative_to(projects_dir().resolve())
    if fast:
        output_dir = output_dir / "fast"
        print("FAST mode checks the code only. Its numbers are not results.")
    print(f"Running {source.name}. If it fails, any previous notebook stays in place.", flush=True)
    record = {
        "source_sha256": _digest(source),
        "lock_sha256": _digest(settings.ROOT / "uv.lock"),
        "fast": fast,
        "seed": settings.SEED,
        "override_keys": sorted(overrides),
    }
    result = nbrun.execute(
        source, fast=fast, timeout=timeout, overrides=overrides, strict=True, output_dir=output_dir
    )
    if record["source_sha256"] != _digest(source):
        raise SystemExit("The source changed during execution. No notebook was replaced.")
    record["finished_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
    result.notebook.metadata["dskit"] = record
    if fast:
        result.notebook.cells.insert(
            0,
            nbformat.v4.new_markdown_cell(
                "**FAST mode checks the code only. These numbers are not results.**"
            ),
        )
    # Notebook writers can split long text into lines. Hash the form readers will see.
    result.notebook.metadata.dskit["cells_sha256"] = _cell_digest(
        nbformat.reads(nbformat.writes(result.notebook), as_version=4)
    )
    with TemporaryDirectory(dir=source.parent) as directory:
        staged = Path(directory) / target.name
        nbformat.write(result.notebook, staged)
        staged.replace(target)
    print(f"Ran {source.name} in {result.seconds:.0f} seconds.")
    for line in result.warnings:
        print(f"Warning in {line}")
    return target


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="dskit", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    new_parser = commands.add_parser("new", help="copy a template into a new project folder")
    new_parser.add_argument("template", help="e.g. 04-classification/binary_classification")
    new_parser.add_argument("dest", help="project name, created as projects/<name>")
    commands.add_parser("list", help="list available templates")
    find_parser = commands.add_parser("find", help="search templates and worked examples")
    find_parser.add_argument("words", nargs="+", help="words to find, such as forecast or survey")
    doctor_parser = commands.add_parser(
        "doctor", help="check the setup, the GPU, and the data (same as poe doctor)"
    )
    doctor_parser.add_argument(
        "--datasets", action="store_true", help="list every dataset, not only a summary"
    )
    run_parser = commands.add_parser("run", help="run a notebook .py file and save it as .ipynb")
    run_parser.add_argument("file", help="e.g. projects/my-project/tabular_regression.py")
    run_parser.add_argument(
        "--fast", action="store_true", help="check code and save .fast.ipynb separately"
    )
    status_parser = commands.add_parser(
        "status", help="check the saved run against its source and uv.lock"
    )
    status_parser.add_argument("file", help="path to the project .py file")
    run_parser.add_argument(
        "--timeout", type=int, default=3600, help="seconds one cell may run (default 3600)"
    )
    run_parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="change one CONFIG value for this run; repeat for more (e.g. --set TEST_SIZE=0.2)",
    )
    args = parser.parse_args(argv)
    if args.command == "doctor":
        from dskit import doctor

        doctor.main(["--datasets"] if args.datasets else [])
    elif args.command == "list":
        print("\n".join(available()))
    elif args.command == "find":
        matches = catalog.search(" ".join(args.words))
        if not matches:
            raise SystemExit("No matches. Try fewer words or use 'dskit list' for all templates.")
        for item in matches:
            print(f"{item.kind} | {item.title}")
            print("  " + (item.path if item.kind == "Worked example" else item.command))
    elif args.command == "run":
        print(f"Saved {_show(run(args.file, args.timeout, args.set, fast=args.fast))}")
    elif args.command == "status":
        status(args.file)
    else:
        target = new(args.template, args.dest)
        file = _quoted(
            _show(target / Path(args.template.replace("\\", "/")).with_suffix(".py").name)
        )
        print(f"Created {_show(target)}")
        print("Fill in decision_brief.md with the decision owner before opening the data.")
        print(f"Edit the CONFIG cell in {file}, then run the command below.")
        print(f"uv run dskit run {file}")
        if target.resolve().is_relative_to(projects_dir().resolve()):
            print(f"Git ignores {_show(target)}. To keep it safe, see {OWN_WORK}")
        else:
            print("Outside projects/, Git may track your data and results. Check before sharing.")


if __name__ == "__main__":
    main(sys.argv[1:])
