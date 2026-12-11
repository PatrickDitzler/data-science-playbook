"""Optional parts of the install ("extras"), and a clear stop when one is missing.

The standard setup installs `app`, `boosting`, and `nlp`. The large extras (`deep`,
`transformers`, `finetune`) bring in TensorFlow or PyTorch, which are big downloads.
Add them only if you want the notebooks that use them.
"""

from __future__ import annotations

import ast
import importlib.util
import platform
import re
from pathlib import Path

from dskit import settings

STANDARD = ("app", "boosting", "nlp")
LARGE = ("deep", "transformers", "finetune")

# The libraries each extra adds. An extra counts as installed when all of them import.
MODULES = {
    "app": ("streamlit",),
    "boosting": ("lightgbm", "xgboost"),
    "nlp": ("nltk",),
    "deep": ("keras", "tensorflow"),
    "transformers": ("datasets", "torch", "transformers"),
    "finetune": ("accelerate", "datasets", "evaluate", "peft", "torch", "transformers"),
}

# What each extra is for, in a few words.
PURPOSE = {
    "app": "the Streamlit app",
    "boosting": "boosted tree models, many small decision trees added together, from XGBoost and LightGBM",
    "nlp": "the text examples (NLTK)",
    "deep": "neural networks with Keras and TensorFlow",
    "transformers": "PyTorch, for ready-made language models and the physics-informed network",
    "finetune": "training your own copy of an open language model with PyTorch",
}

# dskit modules that need an extra. A notebook may import only these, not the libraries.
DSKIT_MODULES = {
    "dskit.deep.autoencoder": "deep",
    "dskit.deep.keras_tabular": "deep",
    "dskit.deep.training": "deep",
    "dskit.deep.pinn": "transformers",
    "dskit.nlp.transformer": "transformers",
    "dskit.finetune": "finetune",
}

_IMPORT = re.compile(r"^\s*(?:from|import)\s+([A-Za-z_][\w.]*)", re.MULTILINE)


def no_build(extra: str, system: str | None = None, machine: str | None = None) -> str | None:
    """Return one plain sentence if an extra has no build for this computer, else None.

    This is the one place that knows which systems a library does not support. TensorFlow
    and PyTorch publish no builds for Intel Macs, so ``deep``, ``transformers``, and
    ``finetune`` cannot be installed there. Every other extra works on all three systems.
    """
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    if extra in LARGE and system == "Darwin" and machine in {"x86_64", "amd64", "i386"}:
        return (
            f"The '{extra}' extra cannot be installed on an Intel Mac, because TensorFlow and "
            "PyTorch publish no builds for it. Use a Mac with Apple silicon, Windows, or Linux."
        )
    return None


def install_command(extra: str) -> str:
    """Return the command that adds one extra without removing anything already installed."""
    return f"uv sync --inexact --extra {extra}"


def standard_command() -> str:
    """Return the command that installs the standard setup."""
    return "uv sync --inexact " + " ".join(f"--extra {extra}" for extra in STANDARD)


def installed(extra: str) -> bool:
    """Return True when every library of the extra can be imported."""
    return all(importlib.util.find_spec(module) is not None for module in MODULES[extra])


def require(*extras: str) -> None:
    """Stop with one plain sentence if the notebook needs an extra that is missing.

    Call it at the top of a notebook, before importing the libraries it needs.
    """
    for extra in extras:
        if not installed(extra) and no_build(extra):
            raise SystemExit(no_build(extra))
        if not installed(extra):
            raise SystemExit(
                f"This notebook needs the '{extra}' extra ({PURPOSE[extra]}). "
                f"Install it with: {install_command(extra)}"
            )


def _imported_modules(text: str) -> list[str]:
    """Return every module the code imports, as ``package.module`` names."""
    try:
        tree = ast.parse(text)
    except SyntaxError:  # a line that is not plain Python, such as a notebook magic
        return _IMPORT.findall(text)
    modules = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules += [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and not node.level:
            # "from package import name" may import a module called name.
            modules += [node.module, *(f"{node.module}.{alias.name}" for alias in node.names)]
    return modules


def extras_used(source: Path) -> set[str]:
    """Return the extras a notebook uses, read from its import statements."""
    found = set()
    for module in _imported_modules(source.read_text(encoding="utf-8")):
        top = module.split(".")[0]
        found |= {extra for extra, modules in MODULES.items() if top in modules}
        found |= {extra for prefix, extra in DSKIT_MODULES.items() if module.startswith(prefix)}
    if "finetune" in found:
        found.discard("transformers")  # finetune already includes the transformers libraries
    return found


def needed_by(extra: str, sources: list[Path] | None = None) -> list[str]:
    """Return the names of the templates and examples that import an extra."""
    if sources is None:
        root = settings.ROOT
        sources = sorted((root / "templates").glob("*/*.py"))
        sources += sorted((root / "examples").glob("*/*/notebook.py"))
    names = []
    for source in sources:
        if extra in extras_used(source):
            parts = source.relative_to(settings.ROOT).parts
            names.append(parts[2] if parts[0] == "examples" else Path(*parts[1:]).stem)
    return names
