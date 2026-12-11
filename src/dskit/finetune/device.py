"""Pick the hardware to train on and estimate how long a run will take.

The estimate: time one real training step and multiply by the number of steps. You set
the run size in ``CONFIG``; the estimate tells you before you start. You never need a GPU.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable
from math import ceil
from pathlib import Path

from dskit import settings


def limit_threads(n: int | None = None) -> int:
    """Limit how many CPU threads torch uses, and return the limit now in force.

    ``n`` defaults to the ``DSKIT_THREADS`` environment variable, then
    ``OMP_NUM_THREADS``. With neither set, torch picks its own
    default from the computer it runs on. A lower limit keeps the computer usable while
    training, but training is slower. Run sizing measures with whatever limit is in force.
    """
    import torch

    if n is None:
        names = ("DSKIT_THREADS", "OMP_NUM_THREADS")
        raw = next((os.environ[name] for name in names if os.environ.get(name)), None)
        n = int(raw) if raw and raw.strip().isdigit() else None
    if n:
        torch.set_num_threads(max(1, int(n)))
    return torch.get_num_threads()


def detect_device(value: str = "auto") -> str:
    """Return the PyTorch device name: a GPU backend (``"cuda"``, ``"mps"``, ``"xpu"``) or ``"cpu"``.

    ``value`` is a CONFIG ``DEVICE`` setting (auto, cpu, or gpu); ``DSKIT_DEVICE`` overrides
    it. :func:`dskit.device.pick` does the same and also prints why.
    """
    from dskit.device import resolve_device

    return resolve_device(value, "torch")[0]


def describe_device(device: str | None = None) -> str:
    """Return one line saying if this run uses the CPU or a GPU, for the top of a notebook."""
    import torch

    device = device or detect_device()
    kind = "CPU" if device == "cpu" else "GPU"
    return f"device: {device} ({kind}); torch {torch.__version__}"


def resolve_output_dir(path: str | Path) -> Path:
    """Return where a run saves ``path``: as is if absolute, else under ``settings.OUTPUT_DIR``.

    A leading ``models/`` is dropped, so a CONFIG value such as ``models/my-model``
    lands in ``<output dir>/my-model``.
    """
    path = Path(path)
    if path.is_absolute():
        return path
    if path.parts[:1] == ("models",):
        path = Path(*path.parts[1:])
    return settings.OUTPUT_DIR / path


def show_path(path: str | Path) -> str:
    """Return ``path`` relative to the repository root when inside it, with forward slashes."""
    path = Path(path)
    try:
        return path.resolve().relative_to(settings.ROOT.resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def time_call(function: Callable[[], object], repeats: int = 2, warmup: int = 1) -> float:
    """Return the median seconds ``function()`` takes, after ``warmup`` calls that are not timed."""
    for _ in range(warmup):
        function()
    times = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        times.append(time.perf_counter() - start)
    times.sort()
    return times[len(times) // 2]


def wait_for_device(device) -> None:
    """Wait until a GPU has finished the work sent to it. On the CPU this does nothing.

    A GPU call returns before the work is done, so a clock read without this wait stops
    too early and the step looks faster than it is.
    """
    import torch

    backend = getattr(torch, getattr(device, "type", str(device)), None)
    synchronize = getattr(backend, "synchronize", None)
    if synchronize is not None:
        synchronize()


def time_train_step(
    model,
    batch_size: int,
    seq_len: int,
    *,
    task: str = "classification",
    repeats: int = 2,
    seed: int = settings.SEED,
) -> float:
    """Time one training step (forward and backward pass) on a random batch; return seconds.

    ``task`` is ``"classification"`` (integer class labels) or ``"causal_lm"`` (the model
    predicts its own input text). The weights are never updated, so the model does not
    change.
    """
    import torch

    device = next(model.parameters()).device
    generator = torch.Generator().manual_seed(seed)
    vocab = model.config.vocab_size
    input_ids = torch.randint(0, vocab, (batch_size, seq_len), generator=generator).to(device)
    mask = torch.ones_like(input_ids)
    if task == "classification":
        labels = torch.randint(0, model.config.num_labels, (batch_size,), generator=generator)
    elif task == "causal_lm":
        labels = input_ids.clone()
    else:
        raise ValueError(
            f"unknown task {task!r}: this function can only make labels for two tasks. "
            "Use 'classification' or 'causal_lm'."
        )
    labels = labels.to(device)
    was_training = model.training
    model.train()

    def step():
        output = model(input_ids=input_ids, attention_mask=mask, labels=labels)
        output.loss.backward()
        model.zero_grad(set_to_none=True)
        wait_for_device(device)

    try:
        return time_call(step, repeats=repeats)
    finally:
        model.train(was_training)


def estimate_run_seconds(
    step_seconds: float,
    n_train: int,
    batch_size: int,
    epochs: int,
    *,
    eval_rows: int = 0,
    eval_factor: float = 0.35,
    max_steps: int | None = None,
) -> float:
    """Return the estimated run time in seconds: training steps, plus scoring held-out rows.

    ``eval_rows`` is the total number of rows scored over the whole run (validation each
    epoch plus the test set). Scoring a batch costs about ``eval_factor`` of a training step.
    """
    steps = ceil(n_train / batch_size) * epochs
    if max_steps:
        steps = min(steps, max_steps)
    eval_batches = ceil(eval_rows / batch_size) if eval_rows else 0
    return step_seconds * (steps + eval_factor * eval_batches)
