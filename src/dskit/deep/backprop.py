"""Backpropagation by hand for a tiny network: 3 inputs, 2 tanh hidden units, 1 output.

Backpropagation works out how much each parameter adds to the error. Stochastic gradient
descent (SGD) then nudges each parameter to shrink the error, one sample at a time.

The same method is written two ways:

* the named version gives every parameter its own name and applies the chain rule one
  parameter at a time;
* the array version keeps the same numbers in arrays and does each layer in one line.

Both update after every sample, so they give the same numbers.

Names: ``v11`` is the weight from input 1 to hidden unit 1, ``v32`` from input 3 to
hidden unit 2, and so on. ``c1`` and ``c2`` are the hidden biases. ``u1`` and ``u2`` link
the hidden units to the output, and ``c0`` is the output bias. Hidden units use tanh,
which squashes any number into the range -1 to 1. The output is not transformed. The
loss for one sample is the squared error ``(out - y)**2``.
"""

from __future__ import annotations

import numpy as np

PARAM_NAMES = ("v11", "v12", "v21", "v22", "v31", "v32", "c1", "c2", "u1", "u2", "c0")


def tanh_slope(z):
    """Return the slope of tanh at ``z``: ``1 - tanh(z)**2``."""
    return 1 - np.tanh(z) ** 2


def predict_one(params: dict, x1, x2, x3) -> dict:
    """Run one forward pass for one sample and return its values.

    Returns the hidden values before (``z1``, ``z2``) and after (``h1``, ``h2``) tanh,
    and the output ``out``.
    """
    z1 = params["v11"] * x1 + params["v21"] * x2 + params["v31"] * x3 + params["c1"]
    z2 = params["v12"] * x1 + params["v22"] * x2 + params["v32"] * x3 + params["c2"]
    h1, h2 = np.tanh(z1), np.tanh(z2)
    out = params["u1"] * h1 + params["u2"] * h2 + params["c0"]
    return {"z1": z1, "z2": z2, "h1": h1, "h2": h2, "out": out}


def chain_rule_gradients(params: dict, x1, x2, x3, y) -> dict:
    """Return the gradient of the squared error for every named parameter, by the chain rule."""
    forward = predict_one(params, x1, x2, x3)
    d_out = 2 * (forward["out"] - y)  # dL/d out
    d_z1 = d_out * params["u1"] * tanh_slope(forward["z1"])  # dL/d z1
    d_z2 = d_out * params["u2"] * tanh_slope(forward["z2"])  # dL/d z2
    return {
        "v11": d_z1 * x1, "v12": d_z2 * x1,
        "v21": d_z1 * x2, "v22": d_z2 * x2,
        "v31": d_z1 * x3, "v32": d_z2 * x3,
        "c1": d_z1, "c2": d_z2,
        "u1": d_out * forward["h1"], "u2": d_out * forward["h2"],
        "c0": d_out,
    }  # fmt: skip


def sgd_by_name(X, y, epochs: int, start: dict, lr: float = 0.05):
    """Train with SGD, updating each named parameter after every sample.

    ``X`` has three columns. Returns ``(params, history)``: the trained parameters and
    the mean loss of each epoch (each sample's loss is measured before its update).
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    params = {name: float(start[name]) for name in PARAM_NAMES}
    history = []
    for _epoch in range(epochs):
        losses = []
        for (x1, x2, x3), target in zip(X, y, strict=True):
            losses.append(float((predict_one(params, x1, x2, x3)["out"] - target) ** 2))
            grads = chain_rule_gradients(params, x1, x2, x3, target)
            params = {name: float(params[name] - lr * grads[name]) for name in PARAM_NAMES}
        history.append(float(np.mean(losses)))
    return params, np.array(history)


def to_arrays(params: dict) -> dict:
    """Return the parameters packed into ``V`` (3x2), ``c`` (2,), ``u`` (2,) and ``c0``."""
    weights = [
        [params["v11"], params["v12"]],
        [params["v21"], params["v22"]],
        [params["v31"], params["v32"]],
    ]
    return {
        "V": np.array(weights, dtype=float),
        "c": np.array([params["c1"], params["c2"]], dtype=float),
        "u": np.array([params["u1"], params["u2"]], dtype=float),
        "c0": float(params["c0"]),
    }


def from_arrays(params: dict) -> dict:
    """Undo :func:`to_arrays` and return the named parameters. ``params`` is its output."""
    values = [*params["V"].ravel(), *params["c"], *params["u"], params["c0"]]
    return {name: float(value) for name, value in zip(PARAM_NAMES, values, strict=True)}


def predict(params: dict, X) -> np.ndarray:
    """Return predictions for every row of ``X`` (shape ``(n, 3)``) at once.

    ``params`` holds the parameters as arrays, from :func:`to_arrays`.
    """
    X = np.atleast_2d(np.asarray(X, dtype=float))
    return np.tanh(X @ params["V"] + params["c"]) @ params["u"] + params["c0"]


def array_gradients(params: dict, x, y) -> dict:
    """Return the gradients for one sample ``x`` (shape ``(3,)``), as arrays like ``params``."""
    x = np.asarray(x, dtype=float)
    z = x @ params["V"] + params["c"]  # hidden values before tanh, shape (2,)
    h = np.tanh(z)
    d_out = 2 * (h @ params["u"] + params["c0"] - y)
    d_z = d_out * params["u"] * tanh_slope(z)
    return {"V": np.outer(x, d_z), "c": d_z, "u": d_out * h, "c0": d_out}


def sgd_with_arrays(X, y, epochs: int, start: dict, lr: float = 0.05):
    """Train with the same SGD as :func:`sgd_by_name`, written with arrays. Same returns."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    weights = to_arrays(start)
    history = []
    for _epoch in range(epochs):
        losses = []
        for x_i, y_i in zip(X, y, strict=True):
            losses.append(float((predict(weights, x_i)[0] - y_i) ** 2))
            grads = array_gradients(weights, x_i, y_i)
            weights = {name: weights[name] - lr * grads[name] for name in weights}
        history.append(float(np.mean(losses)))
    return from_arrays(weights), np.array(history)


def finite_difference_gradients(params: dict, x1, x2, x3, y, eps: float = 1e-6) -> dict:
    """Estimate each gradient by nudging that parameter up and down by ``eps``.

    Use it to check :func:`chain_rule_gradients`.
    """
    grads = {}
    for name in PARAM_NAMES:
        raised, lowered = dict(params), dict(params)
        raised[name] += eps
        lowered[name] -= eps
        loss_raised = (predict_one(raised, x1, x2, x3)["out"] - y) ** 2
        loss_lowered = (predict_one(lowered, x1, x2, x3)["out"] - y) ** 2
        grads[name] = float((loss_raised - loss_lowered) / (2 * eps))
    return grads
