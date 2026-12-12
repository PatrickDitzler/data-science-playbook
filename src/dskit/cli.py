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
import shutil
import sys
from pathlib import Path

from dskit import catalog, extras, settings

README = """# {name}

Started from `templates/{template}.py` in the data-science-playbook.

1. Fill in `decision_brief.md` with the person who owns the decision, before you open the data.
2. Edit the `CONFIG` cell at the top of `{file}` to point at your data.
3. Run `uv run dskit run {path}` from the playbook folder.
   This saves `{stem}.ipynb`, with every output, next to the file.
   You can also open the file in VS Code or Jupyter and run it there.
   If this folder is outside the playbook folder, add `--project <playbook folder>` after `uv run`.
4. Replace this README with your question, data source, and findings.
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
        file=source.name,
        path=_quoted(_show(target / source.name)),
        stem=source.stem,
    )
    (target / "README.md").write_text(readme, encoding="utf-8")
    return target


def run(file: str, timeout: int, settings_to_change: list[str] | None = None) -> Path:
    """Run a notebook source in its own folder and return the ``.ipynb`` saved next to it."""
    import nbformat

    from dskit import nbrun

    source = Path(file).resolve()
    if not source.is_file() or source.suffix.lower() != ".py":
        raise SystemExit(
            f"Expected a notebook source file at {file!r}. Pass the path to the .py file."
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
    print(f"Running {source.name}; this can take a minute or two.", flush=True)
    result = nbrun.execute(source, fast=settings.FAST, timeout=timeout, overrides=overrides)
    target = source.with_suffix(".ipynb")
    nbformat.write(result.notebook, target)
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
        print(f"Saved {_show(run(args.file, args.timeout, args.set))}")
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
