"""Helpers for training Keras models: seeds, early stopping, class weights, timing, and plots."""

from __future__ import annotations

import time

import keras  # dskit.deep/__init__.py picks the backend before this import
import matplotlib.pyplot as plt
import numpy as np
from sklearn.utils.class_weight import compute_class_weight


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Fix the random seeds of Python, NumPy, and Keras so runs repeat.

    ``deterministic=True`` also makes TensorFlow give the exact same numbers each run.
    Without it, the last digits can differ. It can slow training down.
    """
    keras.utils.set_random_seed(seed)
    if deterministic and keras.backend.backend() == "tensorflow":
        import tensorflow as tf

        tf.config.experimental.enable_op_determinism()


def early_stopping(monitor: str = "val_loss", patience: int = 5, **kwargs):
    """Stop training when ``monitor`` stops improving, and keep the best weights.

    An epoch is one full pass over the training data. ``patience`` is how many epochs in
    a row may pass without improvement before training stops. Stopping early keeps the
    model from memorizing the training data (overfitting). Keras works out whether
    ``monitor`` should go up or down.
    """
    kwargs.setdefault("restore_best_weights", True)
    return keras.callbacks.EarlyStopping(monitor=monitor, patience=patience, **kwargs)


def balanced_class_weights(y) -> dict:
    """Weight each class in ``y`` by ``n_samples / (n_classes * count)``, for Keras.

    Rare classes get weights above 1 and common ones below 1. So each class counts the
    same in total when the model learns, and the model cannot ignore the rare one.
    """
    y = np.asarray(y).ravel()
    classes = np.unique(y)
    weights = compute_class_weight("balanced", classes=classes, y=y)
    return dict(zip(classes.tolist(), weights.tolist(), strict=True))


def timed_fit(model, *args, **kwargs):
    """Run ``model.fit(...)`` and also return how many seconds it took."""
    start = time.perf_counter()
    history = model.fit(*args, **kwargs)
    return history, time.perf_counter() - start


def epochs_run(history) -> int:
    """Return the number of epochs actually trained. Early stopping can end before ``epochs``."""
    logs = history.history if hasattr(history, "history") else history
    return len(next(iter(logs.values())))


def plot_history(history, metric: str = "accuracy", title: str | None = None, ax=None):
    """Plot one metric per epoch, for the training data and the held-out validation data."""
    logs = history.history if hasattr(history, "history") else history
    if metric not in logs:
        raise KeyError(
            f"{metric!r} is not in the training history, so it cannot be plotted. "
            f"Pick one of: {sorted(logs)}"
        )
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4))
    epochs = np.arange(1, len(logs[metric]) + 1)
    ax.plot(epochs, logs[metric], "-", label=f"Training {metric}")
    if f"val_{metric}" in logs:
        ax.plot(epochs, logs[f"val_{metric}"], ":", label=f"Validation {metric}")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(metric.replace("_", " ").capitalize())
    ax.set_title(title or f"Training and validation {metric}", fontsize=13, fontweight="bold")
    ax.legend()
    return ax
