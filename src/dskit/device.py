"""Choose CPU or GPU, the same way in every notebook.

A notebook sets ``DEVICE = "auto"``, ``"cpu"``, or ``"gpu"`` in its CONFIG cell. The
environment variable ``DSKIT_DEVICE`` overrides it, so a cloud job can change it without
editing the file. ``"auto"`` uses a GPU when the installed library reports one it can
use, and the CPU otherwise. Asking for ``"gpu"`` when there is none prints one sentence
and uses the CPU.

``pick(setting, library)`` does all of that and prints one line saying why. ``library`` is
``"torch"``, ``"keras"``, or ``"xgboost"``. The name it returns is the one that library
expects. PyTorch: ``"cuda"`` (NVIDIA, or AMD through ROCm), ``"mps"`` (Apple), ``"xpu"``
(Intel), or ``"cpu"``. XGBoost: ``"cuda"`` or ``"cpu"``. Keras: ``"gpu"`` or ``"cpu"``.
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
from functools import cache

SETTINGS = ("auto", "cpu", "gpu")
LIBRARIES = ("torch", "keras", "xgboost")

#: one sentence for Windows, where current TensorFlow has no GPU build
TF_WINDOWS = (
    "TensorFlow has no GPU build for native Windows, so Keras runs on the CPU there. "
    "To use the GPU, run the project inside WSL2."
)


def setting(value: str = "auto") -> tuple[str, str]:
    """Return the setting in force and where it came from (``DSKIT_DEVICE`` wins)."""
    from_env = os.environ.get("DSKIT_DEVICE", "").strip().lower()
    if from_env:
        chosen, source = from_env, "DSKIT_DEVICE"
    else:
        chosen, source = str(value).strip().lower(), "DEVICE"
    if chosen not in SETTINGS:
        raise ValueError(
            f"{source} is {chosen!r}, which is not a device setting. Use one of: auto, cpu, gpu."
        )
    return chosen, source


@cache
def nvidia_gpu() -> bool:
    """Return True when an NVIDIA driver reports a GPU. Needs no Python library."""
    nvidia_smi = shutil.which("nvidia-smi")
    if nvidia_smi is None:
        return False
    try:
        listing = subprocess.run(
            [nvidia_smi, "-L"], capture_output=True, text=True, timeout=20, check=False
        )
    except (OSError, subprocess.SubprocessError):
        return False
    return listing.returncode == 0 and bool(listing.stdout.strip())


def _torch_gpu() -> tuple[str | None, str]:
    """Return (device, detail) when PyTorch can use a GPU, else (None, why not)."""
    try:
        import torch
    except ImportError:
        return None, "PyTorch is not installed"
    # CUDA covers NVIDIA, and AMD through ROCm builds.
    # mps and xpu are checked only if this PyTorch has them.
    for name, backend in (
        ("cuda", torch.cuda),
        ("mps", getattr(torch.backends, "mps", None)),
        ("xpu", getattr(torch, "xpu", None)),
    ):
        if backend is not None and backend.is_available():
            return name, f"PyTorch reports a usable GPU ({name})"
    if nvidia_gpu():
        return None, "the installed PyTorch is a CPU build, though this computer has a GPU"
    return None, "PyTorch finds no usable GPU"


def _keras_gpu() -> tuple[str | None, str]:
    """Return ("gpu", detail) when TensorFlow can use a GPU, else (None, why not)."""
    if platform.system() == "Windows":
        return None, "TensorFlow has no GPU build for native Windows (WSL2 has one)"
    try:
        import tensorflow as tf
    except ImportError:
        return None, "TensorFlow is not installed"
    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        return "gpu", f"TensorFlow sees {len(gpus)} GPU(s)"
    return None, "TensorFlow finds no usable GPU"


def _xgboost_gpu() -> tuple[str | None, str]:
    """Return ("cuda", detail) when XGBoost can use a GPU, else (None, why not)."""
    if platform.system() == "Darwin":
        return None, "XGBoost has no GPU support on macOS"
    try:
        import xgboost
    except ImportError:
        return None, "XGBoost is not installed"
    if not xgboost.build_info().get("USE_CUDA"):
        return None, "the installed XGBoost was built without GPU support"
    if not nvidia_gpu():
        return None, "XGBoost finds no usable GPU (it needs an NVIDIA GPU)"
    return "cuda", "XGBoost can use the GPU (cuda)"


GPU_CHECKS = {"torch": _torch_gpu, "keras": _keras_gpu, "xgboost": _xgboost_gpu}


def resolve_device(value: str = "auto", library: str = "torch") -> tuple[str, str]:
    """Return ``(device, reason)`` for ``library``. See the module notes for the names."""
    if library not in GPU_CHECKS:
        raise ValueError(
            f"library is {library!r}, which has no device check. "
            f"Use one of: {', '.join(LIBRARIES)}."
        )
    chosen, source = setting(value)
    if chosen == "cpu":
        return "cpu", f'{source} is "cpu"'
    gpu, detail = GPU_CHECKS[library]()
    if gpu is not None:
        return gpu, f'{source} is "{chosen}" and {library} can use the GPU: {detail}'
    if chosen == "gpu":
        return "cpu", f"you asked for a GPU, but {detail}, so this runs on the CPU"
    return "cpu", f'{source} is "auto" and {detail}'


def _hide_gpus_from_tensorflow() -> None:
    """Keep TensorFlow on the CPU. Works best before TensorFlow is first imported."""
    if platform.system() == "Windows":
        # TensorFlow has no GPU build for Windows, and the setting below would also hide
        # the GPU from PyTorch and XGBoost in the same process.
        return
    if "tensorflow" not in sys.modules:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
        return
    import tensorflow as tf

    try:
        tf.config.set_visible_devices([], "GPU")
    except RuntimeError:  # TensorFlow already started on its devices; it keeps them
        pass


def pick(value: str = "auto", library: str = "torch") -> str:
    """Resolve the device, print one line saying which and why, and return its name."""
    name, reason = resolve_device(value, library)
    if library == "keras" and name == "cpu":
        _hide_gpus_from_tensorflow()
    print(f"device: {name} ({reason})")
    return name
