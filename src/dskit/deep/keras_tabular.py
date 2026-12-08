"""Keras neural networks that sort table rows into classes: build, inspect, save, reload."""

from __future__ import annotations

import itertools
import tempfile
from pathlib import Path

import keras  # dskit.deep/__init__.py picks the backend before this import
import numpy as np
import pandas as pd


def to_dense(X) -> np.ndarray:
    """Turn an array, DataFrame, or SciPy sparse matrix into a float32 NumPy array."""
    if hasattr(X, "toarray"):
        X = X.toarray()
    return np.asarray(X, dtype="float32")


def build_dense_classifier(
    n_features: int,
    hidden: tuple[int, ...] | list[int] = (128,),
    n_classes: int = 2,
    *,
    activation: str = "relu",
    dropout: float = 0.0,
    optimizer="adam",
    metrics: tuple[str, ...] = ("accuracy",),
    name: str | None = None,
) -> keras.Sequential:
    """Build a ready-to-train neural network from a list of hidden-layer sizes.

    With two classes, the output is one probability (sigmoid) and the loss is binary
    cross-entropy. With more classes, the output is one probability per class (softmax)
    and labels must be integers. ``dropout`` randomly switches off a share of units after
    each hidden layer, which helps stop the model memorizing the training data.
    """
    if n_classes < 2:
        raise ValueError(
            f"n_classes is {n_classes}, but a classifier needs at least 2 classes. "
            "Pass n_classes=2 or more."
        )
    layers: list = [keras.Input(shape=(n_features,))]
    for width in hidden:
        layers.append(keras.layers.Dense(width, activation=activation))
        if dropout:
            layers.append(keras.layers.Dropout(dropout))
    if n_classes == 2:
        layers.append(keras.layers.Dense(1, activation="sigmoid"))
        loss = "binary_crossentropy"
    else:
        layers.append(keras.layers.Dense(n_classes, activation="softmax"))
        loss = "sparse_categorical_crossentropy"
    model = keras.Sequential(layers, name=name)
    model.compile(optimizer=optimizer, loss=loss, metrics=list(metrics))
    return model


def predict_proba(model, X) -> np.ndarray:
    """Return predicted probabilities, with no progress bar. One column comes back as 1-D."""
    proba = model.predict(to_dense(X), verbose=0)
    return proba.ravel() if proba.shape[-1] == 1 else proba


def count_parameters(n_features: int, hidden: tuple[int, ...] | list[int], n_outputs: int = 1):
    """Return the count of weights plus biases in each layer, as Keras ``count_params`` does."""
    widths = [n_features, *hidden, n_outputs]
    return [width_in * width_out + width_out for width_in, width_out in itertools.pairwise(widths)]


def summary_frame(model) -> pd.DataFrame:
    """Return each layer's name, type, output shape, and parameter count as a table.

    Use it in notebooks instead of ``model.summary()``, which prints terminal color codes.
    """
    rows = [
        {
            "layer": layer.name,
            "type": layer.__class__.__name__,
            "output shape": str(tuple(layer.output.shape)),
            "parameters": layer.count_params(),
        }
        for layer in model.layers
    ]
    return pd.DataFrame(rows).set_index("layer")


def save_and_reload(model, X, path: str | Path | None = None) -> tuple[keras.Model, float]:
    """Save ``model`` as a ``.keras`` file, load it back, and compare predictions.

    Returns the reloaded model and the largest gap between the two models' predictions
    on ``X``. A gap of 0.0 means the saved file is exact. Without a ``path`` the file goes
    to a temporary folder that is deleted afterwards.
    """
    X = to_dense(X)
    if path is None:
        with tempfile.TemporaryDirectory() as folder:
            return save_and_reload(model, X, Path(folder) / "model.keras")
    path = Path(path)
    if path.suffix != ".keras":
        raise ValueError(
            f"{path.name} does not end in .keras, so Keras cannot save it in its own format. "
            "Pass a path that ends in .keras."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    model.save(path)
    reloaded = keras.models.load_model(path)
    gap = float(np.max(np.abs(model.predict(X, verbose=0) - reloaded.predict(X, verbose=0))))
    return reloaded, gap
