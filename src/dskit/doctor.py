"""`uv run poe doctor`: check your setup, and say how to fix anything that is wrong.

Each check prints one line that starts with OK or NOT OK. Datasets get one summary
line; ``uv run python -m dskit.doctor --datasets`` lists each one. Under every NOT OK line is
the exact command that fixes it. The command fails only when the standard setup is
broken. Missing optional parts are listed but do not count as errors.
"""

from __future__ import annotations

import importlib.util
import logging
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass

from dskit import device, extras, settings
from dskit.data import registry

UV_INSTALL = {
    "Windows": 'powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"',
    "other": "curl -LsSf https://astral.sh/uv/install.sh | sh",
}


@dataclass
class Check:
    """One line of the report: what was checked, if it is OK, and the fix if not."""

    name: str
    ok: bool
    detail: str = ""
    fix: str = ""
    required: bool = True

    def lines(self) -> list[str]:
        """Return the printed lines: the status line, then the fix when there is one."""
        status = "OK" if self.ok else ("NOT OK" if self.required else "NOT OK (optional)")
        printed = [f"{status:<18} {self.name}" + (f": {self.detail}" if self.detail else "")]
        if not self.ok and self.fix:
            printed.append(f"{'':<18}   fix: {self.fix}")
        return printed


def uv_install_command(system: str | None = None) -> str:
    """Return the command that installs uv on this system."""
    return UV_INSTALL["Windows" if (system or platform.system()) == "Windows" else "other"]


def check_uv(which=shutil.which, run=subprocess.run) -> Check:
    """Return a check that uv is installed, with its version."""
    path = which("uv")
    if path is None:
        return Check("uv", False, "not found. uv installs Python and every library.",
                     uv_install_command())  # fmt: skip
    result = run([path, "--version"], capture_output=True, text=True, check=False)
    if result.returncode != 0:
        return Check("uv", False, "found, but it does not run, so it cannot install anything.",
                     uv_install_command())  # fmt: skip
    return Check("uv", True, result.stdout.strip())


def check_python(version=sys.version_info) -> Check:
    """Return a check that Python is 3.13 or newer."""
    text = f"{version[0]}.{version[1]}.{version[2]}"
    if tuple(version[:2]) >= (3, 13):
        return Check("Python", True, text)
    return Check("Python", False, f"{text} is too old. This project needs 3.13 or newer.",
                 "uv python install 3.13, then run the setup script again")  # fmt: skip


def check_explain(find_spec=None) -> Check:
    """Return a check that SHAP and LIME, part of the standard setup, are installed."""
    find_spec = find_spec or importlib.util.find_spec
    missing = [name for name in ("shap", "lime") if find_spec(name) is None]
    if missing:
        return Check("SHAP and LIME", False, f"not installed: {', '.join(missing)}",
                     extras.standard_command())  # fmt: skip
    return Check("SHAP and LIME", True, "explain single predictions")


def check_extra(extra: str, installed=extras.installed, needed_by=extras.needed_by) -> Check:
    """Return a check that one extra is installed, and which notebooks use it."""
    users = needed_by(extra)
    detail = extras.PURPOSE[extra] + (f". Used by: {', '.join(users)}" if users else "")
    required = extra in extras.STANDARD
    blocked = extras.no_build(extra)
    if blocked and not installed(extra):
        return Check(f"extra '{extra}'", False, blocked, required=False)
    if installed(extra):
        return Check(f"extra '{extra}'", True, detail, required=required)
    fix = extras.standard_command() if required else extras.install_command(extra)
    return Check(f"extra '{extra}'", False, detail, fix, required=required)


def check_dataset(dataset) -> Check:
    """Return a check that one dataset is downloaded, and what notebooks use if not."""
    name = f"dataset '{dataset.name}'"
    if dataset.is_cached():
        return Check(name, True, "downloaded", required=False)
    # The shared sample can be the whole dataset, so it is not called small here.
    fallback = "the shared sample" if dataset.has_sample() else "stand-in data"
    if getattr(dataset, "kind", "") == "local":  # cannot be downloaded
        return Check(name, False, "its license does not allow sharing, so bring your own copy "
                     f"(docs/data-sources.md). "
                     f"Notebooks use {fallback}", required=False)  # fmt: skip
    return Check(name, False, f"not downloaded. Notebooks use {fallback} until you get it",
                 dataset.how_to_get(), required=False)  # fmt: skip


def dataset_summary(checks: list[Check]) -> str:
    """Return one line on the datasets, so a fresh setup does not open with many NOT OK lines."""
    have = sum(check.ok for check in checks)
    if have == len(checks):
        return f"All {have} datasets are downloaded."
    return (
        f"{have} of {len(checks)} datasets are downloaded. The others use the shared sample or "
        "stand-in data, so every notebook still runs.\n"
        "Get the public ones with: uv run poe fetch\n"
        "See each dataset: uv run python -m dskit.doctor --datasets"
    )


def _home_page_runs() -> str | None:
    """Run the app's home page once without a browser. Return the error message, or None."""
    from streamlit.testing.v1 import AppTest

    # Outside a real app Streamlit logs a harmless "missing ScriptRunContext"
    # warning. Hide it. Streamlit gives each of its loggers its own level,
    # so set every one, not only the parent.
    for name in ["streamlit", *logging.root.manager.loggerDict]:
        if name.startswith("streamlit"):
            logging.getLogger(name).setLevel(logging.ERROR)
    app_dir = str(settings.ROOT / "app")
    sys.path.insert(0, app_dir)
    try:
        app_test = AppTest.from_file(str(settings.ROOT / "app" / "Home.py"), default_timeout=60)
        app_test.run()
        return str(app_test.exception[0].message) if app_test.exception else None
    finally:
        sys.path.remove(app_dir)
        sys.modules.pop("common", None)


def check_app(installed=extras.installed, home_page_runs=_home_page_runs) -> Check:
    """Return a check that the app's home page loads."""
    if not installed("app"):
        return Check("app", False, "Streamlit is not installed", extras.standard_command())
    error = home_page_runs()
    if error:
        return Check("app", False, f"the home page failed to load: {error}",
                     "uv run pytest tests/app -q  (shows the full error)")  # fmt: skip
    return Check("app", True, "the home page loads; start it with: uv run poe app")


GPU_SETUP = {
    "Windows": "powershell -ExecutionPolicy Bypass -File setup.ps1 -Gpu",
    "other": "bash setup.sh --gpu",
}
LIBRARY_NAMES = {"torch": "PyTorch", "keras": "Keras (TensorFlow)", "xgboost": "XGBoost"}


def gpu_setup_command(system: str | None = None) -> str:
    """Return the setup command that installs the GPU builds on this system."""
    return GPU_SETUP["Windows" if (system or platform.system()) == "Windows" else "other"]


def check_gpu(nvidia=device.nvidia_gpu, system=None, machine=None, usable=False) -> Check:
    """Return a check of whether this computer has a GPU. None is fine: all runs on the CPU.

    ``usable`` is True when an installed library already reports a GPU it can use.
    """
    system = system or platform.system()
    machine = (machine or platform.machine()).lower()
    if usable or nvidia() or (system == "Darwin" and machine == "arm64"):
        return Check("GPU found", True, "yes")
    return Check("GPU found", True, "no NVIDIA or Apple GPU. Every notebook runs on the CPU")


def check_gpu_library(
    library: str, gpu_checks=None, nvidia=device.nvidia_gpu, system=None
) -> Check:
    """Return a check of whether one library can use the GPU, and what "auto" picks for it."""
    gpu_checks = gpu_checks or device.GPU_CHECKS
    name = LIBRARY_NAMES[library]
    if library == "keras" and (system or platform.system()) == "Windows":
        return Check(name, True, device.TF_WINDOWS, required=False)
    gpu, detail = gpu_checks[library]()
    if gpu is not None:
        return Check(name, True, f'can use the GPU. "auto" picks {gpu}', required=False)
    if nvidia():  # there is a GPU, but this library's CPU build is installed
        return Check(name, False, 'has a CPU build only, so "auto" picks cpu',
                     gpu_setup_command(system), required=False)  # fmt: skip
    return Check(name, True, f'{detail}. "auto" picks cpu', required=False)


GPU_LIBRARIES = {"torch": "torch", "keras": "tensorflow", "xgboost": "xgboost"}


def check_device_setting() -> Check | None:
    """Return a check about DSKIT_DEVICE, or None when it is not set."""
    try:
        chosen, source = device.setting()
    except ValueError as exc:
        return Check("DSKIT_DEVICE", False, str(exc), "set DSKIT_DEVICE to auto, cpu, or gpu",
                     required=False)  # fmt: skip
    if source != "DSKIT_DEVICE":
        return None
    return Check("DSKIT_DEVICE", True, f'is "{chosen}". It overrides DEVICE in every notebook')


def compute_checks() -> list[Check]:
    """Return the CPU and GPU checks for the libraries that are installed."""
    libraries = []
    for library, module in GPU_LIBRARIES.items():
        if importlib.util.find_spec(module) is not None:
            libraries.append(check_gpu_library(library))
    usable = any("can use the GPU" in check.detail for check in libraries)
    setting = check_device_setting()
    return [check_gpu(usable=usable), *libraries] + ([setting] if setting else [])


DATASETS = "Datasets (optional: every notebook also runs on the shared sample or stand-in data)"


def run_checks() -> dict[str, list[Check]]:
    """Return every check, grouped under the section titles the report prints."""
    return {
        "Tools": [check_uv(), check_python(), check_explain()],
        "Extras (optional ones add the larger notebooks)": [
            check_extra(extra) for extra in extras.STANDARD + extras.LARGE
        ],
        "App": [check_app()],
        "CPU or GPU (optional: every notebook also runs on the CPU)": compute_checks(),
        DATASETS: [check_dataset(registry.get(name)) for name in registry.names()],
    }


def main(argv: list[str] | None = None) -> None:
    """Print the report, then exit with 1 if the standard setup is broken, else 0."""
    show_datasets = "--datasets" in (sys.argv[1:] if argv is None else argv)
    print("Checking your setup...")
    sections = run_checks()
    for title, section in sections.items():
        print(f"\n{title}")
        if title == DATASETS and not show_datasets:
            print(dataset_summary(section))
            continue
        for check in section:
            print("\n".join(check.lines()))
    # Datasets have their own summary line, so they stay out of these counts.
    checks = []
    for title, section in sections.items():
        if title != DATASETS:
            checks.extend(section)
    broken = [check for check in checks if check.required and not check.ok]
    optional = [check for check in checks if not check.required and not check.ok]
    print()
    if broken:
        problems = "problem" if len(broken) == 1 else "problems"
        print(f"{len(broken)} {problems} with the standard setup. Run the fix commands above.")
    else:
        print("The standard setup is working.")
    if optional:
        parts = "optional part is" if len(optional) == 1 else "optional parts are"
        print(
            f"{len(optional)} {parts} not installed. "
            "You only need them for the notebooks named above."
        )
    sys.exit(1 if broken else 0)


if __name__ == "__main__":
    main()
