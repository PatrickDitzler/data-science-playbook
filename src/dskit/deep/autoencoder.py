"""A small Keras autoencoder for table rows: it learns to rebuild typical rows.

An autoencoder squeezes each row through a narrow middle layer (the bottleneck) and then
rebuilds it. It can only keep the patterns most rows share, so rows that break those
patterns come back with a large error. Score rows with
``dskit.anomaly.rebuild_error(X, model.predict(X))``.
"""

from __future__ import annotations

import keras  # dskit.deep/__init__.py picks the backend before this import


def build_autoencoder(
    n_features: int,
    hidden: tuple[int, ...] | list[int] = (32,),
    bottleneck: int = 8,
    *,
    activation: str = "relu",
    name: str | None = "autoencoder",
) -> keras.Sequential:
    """Build a ready-to-train autoencoder: ``hidden`` layers in, a bottleneck, the mirror out.

    The output layer has no activation, so it can rebuild any scaled number. Train it with
    the rows as both input and target: ``model.fit(X, X, ...)``.
    """
    if not 0 < bottleneck < n_features:
        raise ValueError(
            f"bottleneck is {bottleneck} for {n_features} columns. It must be at least 1 and "
            "smaller than the number of columns, or the network can copy rows unchanged."
        )
    layers: list = [keras.Input(shape=(n_features,))]
    layers += [keras.layers.Dense(width, activation=activation) for width in hidden]
    layers.append(keras.layers.Dense(bottleneck, name="bottleneck"))
    mirrored = reversed(list(hidden))
    layers += [keras.layers.Dense(width, activation=activation) for width in mirrored]
    layers.append(keras.layers.Dense(n_features))
    model = keras.Sequential(layers, name=name)
    model.compile(optimizer="adam", loss="mse")
    return model
