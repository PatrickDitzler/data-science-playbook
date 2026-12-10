# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Backpropagation by hand: a tiny network, one derivative at a time
#
# This notebook shows how a neural network learns from its mistakes. Every deep-learning
# library does it the same way, and hides it inside one call. Working it through once by
# hand helps you reason about training problems later.
#
# A neural network is a chain of simple sums and squashing functions with adjustable
# numbers, called weights. Each small sum-and-squash step is a unit, or neuron. The
# network learns by nudging its weights to shrink its error. A gradient says which way,
# and how far, to nudge each weight. Backpropagation is the method that computes these
# gradients, working backward from the output.
#
# This notebook trains a very small network with one hidden layer. A hidden layer is a
# row of units between the inputs and the output. It has three inputs, two hidden units,
# and one output. The hidden units use tanh, which squashes any number into the range -1
# to 1. Training uses plain stochastic gradient descent (SGD): update the weights after
# every single sample.
#
# You see every derivative (a rate of change) written out by name. Then the same method
# is rewritten with arrays. The notebook checks that both versions agree. It also checks
# the hand-made gradients against numerical ones.
#
# **Data:** generated in the notebook. Inputs come from a standard normal distribution.
# The target is the known formula `y = tanh(x1 - x2) + 0.5 * x3`. So you know exactly
# what the network should learn.
#

# %%
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import settings
from dskit.deep.backprop import (
    PARAM_NAMES,
    finite_difference_gradients,
    predict,
    predict_one,
    sgd_by_name,
    sgd_with_arrays,
    tanh_slope,
    to_arrays,
)

pd.set_option("display.precision", 6)

# %% [markdown]
# ## The network and its derivatives
#
# Hidden unit 1 computes `z1 = v11*x1 + v21*x2 + v31*x3 + c1` and `h1 = tanh(z1)`. Unit
# 2 is the same with `v12, v22, v32, c2`. The output is `out = u1*h1 + u2*h2 + c0`. The
# `v` and `u` numbers are weights. The `c` numbers are biases: a constant each unit
# adds, so its output need not be zero when the inputs are.
#
# The loss is the error on one sample, as one number to shrink: `L = (out - y)**2`.
#
# The chain rule from calculus breaks each gradient into small steps and multiplies
# them. You read the steps from the output back toward the input. `dL/dz1` means how
# much `L` changes when you move `z1` a tiny bit.
#
# * output: `dL/d out = 2(out - y)`, so `dL/dc0 = dL/d out` and `dL/du1 = dL/d out * h1`
# * hidden unit 1: `dL/dz1 = dL/d out * u1 * tanh'(z1)`, so `dL/dc1 = dL/dz1`
# * weights into unit 1: `dL/dv11 = dL/dz1 * x1`, `dL/dv21 = dL/dz1 * x2`,
#   `dL/dv31 = dL/dz1 * x3`
#
# Here `tanh'(z) = 1 - tanh(z)**2`. It is close to 1 near zero and close to 0 when `z`
# is large. So a saturated unit, one whose `z` is far from zero, passes back almost no
# gradient.


# %%
def target(X):
    """The function the network should learn: y = tanh(x1 - x2) + 0.5 * x3."""
    X = np.atleast_2d(X)
    return np.tanh(X[:, 0] - X[:, 1]) + 0.5 * X[:, 2]


# Fixed starting values so you can follow every number by hand. Biases start at zero.
start_params = dict(zip(PARAM_NAMES, [0.2, -0.1, -0.3, 0.4, 0.1, 0.3,
                                      0.0, 0.0, 0.5, -0.4, 0.0], strict=True))  # fmt: skip
# How big a step each update takes. Too big overshoots, too small crawls.
learning_rate = 0.02
pd.Series(start_params).to_frame("starting value").T

# %% [markdown]
# ## One sample, step by step
#
# A forward pass runs the inputs through the network to get a prediction. The sample is
# `x1 = 0.8`, `x2 = -0.6`, `x3 = 1.2`.

# %%
x = np.array([0.8, -0.6, 1.2])
y = float(target(x)[0])
params = start_params

# Keep z, the value before tanh, because the derivatives need it.
z1 = params["v11"] * x[0] + params["v21"] * x[1] + params["v31"] * x[2] + params["c1"]
z2 = params["v12"] * x[0] + params["v22"] * x[1] + params["v32"] * x[2] + params["c2"]
h1, h2 = np.tanh(z1), np.tanh(z2)
out = params["u1"] * h1 + params["u2"] * h2 + params["c0"]
loss_before = (out - y) ** 2

print(f"z = ({z1:.3f}, {z2:.3f})   h = ({h1:.3f}, {h2:.3f})")
print(f"prediction = {out:.4f}, target = {y:.4f}, loss = {loss_before:.4f}")

# %% [markdown]
# Next comes the backward pass, written out for every parameter. To check each gradient,
# nudge the parameter a tiny amount `eps` up and down and see how the loss changes:
# `(L(p + eps) - L(p - eps)) / (2 eps)`. This is called a finite difference, and it
# needs no calculus at all.

# %%
d_out = 2 * (out - y)
d_z1 = d_out * params["u1"] * tanh_slope(z1)
d_z2 = d_out * params["u2"] * tanh_slope(z2)

by_hand = {
    "v11": d_z1 * x[0], "v12": d_z2 * x[0],
    "v21": d_z1 * x[1], "v22": d_z2 * x[1],
    "v31": d_z1 * x[2], "v32": d_z2 * x[2],
    "c1": d_z1, "c2": d_z2,
    "u1": d_out * h1, "u2": d_out * h2,
    "c0": d_out,
}  # fmt: skip
gradient_check = pd.DataFrame(
    {
        "chain rule": by_hand,
        "finite difference": finite_difference_gradients(start_params, *x, y),
    }
)
gradient_check["abs difference"] = (
    gradient_check["chain rule"] - gradient_check["finite difference"]
).abs()
gradient_check

# %%
# Step each parameter against its gradient: new = old - learning rate * gradient.
updated = {name: start_params[name] - learning_rate * by_hand[name] for name in PARAM_NAMES}
loss_after = (predict_one(updated, *x)["out"] - y) ** 2
print(f"loss on this sample before the update: {loss_before:.4f}, after: {loss_after:.4f}")

# The library's training loop must make exactly the same update on this one sample.
from_loop, _ = sgd_by_name(x[None, :], [y], 1, start_params, learning_rate)
same = np.allclose(
    [updated[name] for name in PARAM_NAMES], [from_loop[name] for name in PARAM_NAMES]
)
print("hand update equals one step of sgd_by_name:", same)

# %% [markdown]
# ## The training loop
#
# `sgd_by_name` repeats the forward pass, gradients, and update for every sample. It
# does this for a set number of epochs. An epoch is one full pass through all the
# training samples. Here it trains on 200 random samples.
#
# The loss history is the average loss in each epoch. This average of squared errors is
# the mean squared error. Each sample's loss is measured before its update.

# %%
rng = np.random.default_rng(7)
X = rng.standard_normal((200, 3))
y_train = target(X)
epochs = settings.pick(5, 100)

start_time = time.perf_counter()
params_named, history_named = sgd_by_name(X, y_train, epochs, start_params, learning_rate)
named_seconds = time.perf_counter() - start_time
print(f"mean loss: first epoch {history_named[0]:.4f}, last epoch {history_named[-1]:.6f}")

# %%
fig, ax = plt.subplots(figsize=(7, 4))
ax.plot(np.arange(1, epochs + 1), history_named)
ax.set_yscale("log")
ax.set_xlabel("Epoch")
ax.set_ylabel("Mean squared error (log scale)")
ax.set_title("Training loss, named-parameter version", fontsize=13, fontweight="bold")
plt.show()

# %% [markdown]
# ## The same algorithm with arrays
#
# Group the 11 parameters into arrays. `V` is a 3x2 table of input weights, `c` the
# hidden biases, `u` the output weights, and `c0` the output bias. Each layer then
# becomes one line:
#
# * forward: `z = x @ V + c`, `h = tanh(z)`, `out = h @ u + c0`
# * backward: `d_out = 2(out - y)`, `d_z = d_out * u * tanh'(z)`,
#   `du = d_out * h`, `dV = outer(x, d_z)`, `dc = d_z`, `dc0 = d_out`
#
# It still updates one sample at a time, in the same order. So the results should match
# the named version.

# %%
start_time = time.perf_counter()
params_arrays, history_arrays = sgd_with_arrays(X, y_train, epochs, start_params, learning_rate)
array_seconds = time.perf_counter() - start_time

same_params = np.allclose(
    [params_named[name] for name in PARAM_NAMES], [params_arrays[name] for name in PARAM_NAMES]
)
agree = same_params and np.allclose(history_named, history_arrays)
print("named and array results agree:", agree)
pd.DataFrame({"start": start_params, "named": params_named, "arrays": params_arrays}).T

# %%
pd.DataFrame(
    {
        "seconds": [named_seconds, array_seconds],
        "final epoch loss": [history_named[-1], history_arrays[-1]],
    },
    index=["named", "arrays"],
)

# %% [markdown]
# The seconds come from one run, so they vary between computers. Read the
# gap, not the exact numbers.
#
# With two hidden units, the named version is faster here. Each NumPy call has a fixed
# cost, and that cost dominates on arrays this small. The array version wins in two
# other ways. Its code stays the same size however many units you add. And it can push
# a whole batch of samples through the network in one call, as the predictions below do.
#
# ## What did the network learn?
#
# Read the trained weights against the target formula. A unit that copies
# `tanh(x1 - x2)` has input weights near `(1, -1, 0)` or `(-1, 1, 0)`. A unit that
# copies `0.5 * x3` uses mostly `x3`.

# %%
trained = to_arrays(params_arrays)
weights = pd.DataFrame(
    trained["V"].T, index=["unit 1", "unit 2"], columns=["from x1", "from x2", "from x3"]
)
weights["to output"] = trained["u"]
weights

# %% [markdown]
# Test on 1,000 fresh points from the same range as training. Then test on points
# spread twice as wide, which the network rarely saw.
# The baseline column always predicts the mean of the training targets.

# %%
X_new = rng.standard_normal((1_000, 3))
X_wide = 2 * rng.standard_normal((1_000, 3))
test_rows = {}
for name, inputs in [("same range as training", X_new), ("twice as wide", X_wide)]:
    errors = (predict(trained, inputs) - target(inputs)) ** 2
    test_rows[name] = {
        "mean squared error": errors.mean(),
        "share of errors above 0.1": (errors > 0.1).mean(),
        # Baseline: always predict the mean of the training targets.
        "baseline mean squared error": ((y_train.mean() - target(inputs)) ** 2).mean(),
    }
pd.DataFrame(test_rows).T

# %%
fig, ax = plt.subplots(figsize=(6, 4))
# Points along the x3 axis, with x1 = x2 = 0
x3_values = np.linspace(-6, 6, 200)
axis_points = np.column_stack([np.zeros_like(x3_values), np.zeros_like(x3_values), x3_values])
ax.plot(x3_values, target(axis_points), label="target: 0.5 * x3", color="black", linestyle="--")
ax.plot(x3_values, predict(trained, axis_points), label="network")
ax.axvspan(-2, 2, color="grey", alpha=0.15, label="where most training x3 values lie")
ax.set_xlabel("x3 (with x1 = x2 = 0)")
ax.set_ylabel("Output")
ax.set_title("The network along the x3 axis", fontsize=13, fontweight="bold")
ax.legend()
plt.show()

# %% [markdown]
# ## Findings
#
# The numbers below come from the full-data run (the executed notebook in this folder).
#
# * **The hand-made gradients are right.** On the worked sample, all 11 chain-rule
#   gradients agree with the finite differences to within 3e-10. That gap is rounding
#   noise, so the calculus is right.
# * **One update moves the prediction toward the target.** One step lowers that sample's
#   loss from 1.655 to 1.363. A single small step already helps on this sample. It says
#   nothing yet about the other samples.
# * **Training works.** Over 100 epochs of 200 samples, the mean squared error per epoch
#   falls from 0.110 in the first epoch to 0.00059 in the last. In plain words: the
#   network ends up matching the formula closely on the samples it trained on. The first
#   epoch already includes some learning, so 0.110 is not the error of the untrained
#   network.
# * **The named and array versions are the same method.** All 11 trained parameters
#   and the whole loss history agree (`np.allclose`). Only the bookkeeping differs.
# * **Each hidden unit took one part of the formula.** Unit 2 has input weights near
#   `(-1, 1, 0)` and output weight near -1, so it copies `tanh(x1 - x2)`. Unit 1 uses
#   mostly `x3`. It copies `0.5 * x3` by staying in the middle of tanh, where tanh is
#   close to a straight line.
# * **Fitting the training range is not the same as working everywhere.** On fresh
#   points from the same range the mean squared error is 0.0016, and on points spread
#   twice as wide it is 0.062, about 40 times higher. Always predicting the training
#   mean scores 0.79 on the same
#   fresh points, so the network wins by a wide margin. Along the `x3` axis the network's
#   line bends flat beyond the training range, because tanh cannot grow past 1. Test on
#   data that covers the cases you care about.
#
# ## Reuse
#
# * Functions: `dskit.deep.backprop` (`sgd_by_name` for the named-parameter version,
#   `sgd_with_arrays`, `predict`, and `array_gradients` for the array version,
#   `finite_difference_gradients` for checking gradients).
# * For real networks use Keras (see
#   `templates/04-classification/keras_tabular_classifier.py`). It computes the same
#   gradients for you.
