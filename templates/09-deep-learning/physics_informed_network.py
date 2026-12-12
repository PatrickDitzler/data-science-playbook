# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Physics-informed network template
#
# You have a few measurements of one quantity over time, and you know the
# [differential equation](../../docs/glossary.md#patterns-time-and-text) it follows.
# Such an equation links a quantity to its rates of change. Can a model predict past
# your last measurement? A
# [physics-informed neural network](../../docs/glossary.md#patterns-time-and-text)
# (PINN) learns from the data and pays a penalty for breaking your equation. That keeps
# it sensible where you have no data. It can also learn an unknown number in the
# equation, such as a friction value. This
# [template](../../docs/glossary.md#data-and-set-up) is a notebook you copy and point at
# your own data.
#
# Edit only the [`CONFIG`](../../docs/glossary.md#data-and-set-up) cell (the settings at
# the top) and the `equation` function below it. Then run every cell from the top. The
# demo uses ten simulated measurements of a swing slowed by friction.
# The saved outputs come from the original simulation, before the new input checks.
#
# The steps:
# 1. Hold back the last few measurements before fitting either model.
# 2. Compare a plain [neural network](../../docs/glossary.md#patterns-time-and-text)
#    and a PINN on those later measurements.
# 3. Fit both to all measurements, plot their curves up to `T_MAX`, and print the
#    unknowns the PINN estimated.
#
# [Worked example](../../docs/glossary.md#data-and-set-up) (a full notebook with
# results): `examples/09-deep-learning/physics-informed-network/`.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
# PyTorch comes with the "transformers" extra.
from dskit.extras import require

require("transformers")

# %%
CONFIG = {
    # Your data: a path to a CSV, Parquet, or Excel file. None uses the simulated demo.
    "DATA": None,
    # The column with the time of each measurement, and the column with the value.
    "TIME": "time",
    "VALUE": "position",
    # Predict up to this time. The equation is checked from the first measurement to
    # here.
    "T_MAX": 1.0,
    # Numbers in the equation to learn from the data, each with a starting guess.
    # Use {} if you know every number.
    "UNKNOWNS": {"friction": 1.0},
    # How much obeying the equation counts against fitting the data. Try 1, 10, and 100.
    # Too low ignores the equation. Too high ignores the data.
    "PHYSICS_WEIGHT": 10.0,
    # How many of the last measurements to keep back for the check.
    "HOLD_BACK": 3,
    # "auto" uses a GPU if PyTorch can, else the CPU. "cpu" or "gpu" forces one.
    # The DSKIT_DEVICE environment variable overrides it.
    "DEVICE": "auto",
}


def equation(t, u, du, d2u, friction=4.0):
    """How far the equation is from balancing; 0 means it is obeyed exactly.

    u is the value, du its rate of change, d2u the rate of change of that. This one is a
    damped swing: acceleration + friction * speed + stiffness * position = 0. To change it,
    write your own equation as "left side minus right side", divided by a typical size so
    the result is about as big as a value error. Unknown numbers become arguments here,
    with the same names as in UNKNOWNS.
    """
    stiffness = 20.0**2
    return (d2u + friction * du + stiffness * u) / stiffness


# %%
from functools import partial

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from dskit import device, settings
from dskit.data import load_table
from dskit.deep import pinn

DEVICE = device.pick(CONFIG["DEVICE"], "torch")
STEPS = settings.pick(300, 10_000)  # training steps (FAST mode uses 300)

df = pinn.measurements() if CONFIG["DATA"] is None else load_table(CONFIG["DATA"])
if df[[CONFIG["TIME"], CONFIG["VALUE"]]].isna().any().any():
    raise ValueError("Some measurements lack a time or value. Check those rows before fitting.")
df = df.sort_values(CONFIG["TIME"])
times = df[CONFIG["TIME"]].to_numpy()
values = df[CONFIG["VALUE"]].to_numpy()
n_seen = pinn.holdout_index(times, CONFIG["HOLD_BACK"], CONFIG["T_MAX"])
print(f"{len(df)} measurements from {times.min():g} to {times.max():g}")

# Both models share these settings. Only the PINN gets the equation and the unknowns.
plain_fit = partial(pinn.fit, t_max=CONFIG["T_MAX"], steps=STEPS, device=DEVICE)
pinn_fit = partial(
    plain_fit,
    equation=equation,
    physics_weight=CONFIG["PHYSICS_WEIGHT"],
    unknowns=CONFIG["UNKNOWNS"],
)


# %% [markdown]
# ## Check: predict measurements the models never saw
#
# Both models train on all but the last `HOLD_BACK` measurements and predict those. The
# error is the root mean squared error
# ([RMSE](../../docs/glossary.md#scores-for-predicting-numbers)): the typical size of a
# miss. The first row is the simplest possible guess: it repeats the last measurement the
# models saw. Check that the PINN beats both this guess and the plain network.
# If you try several physics weights, these rows become a
# [validation set](../../docs/glossary.md#splitting-and-validation), the rows used to
# choose settings. Save fresh measurements for the final test.

# %%
last_value_misses = values[n_seen - 1] - values[n_seen:]
held_back_errors = {
    "repeat the last value": {
        "error on held-back measurements": np.sqrt(np.mean(last_value_misses**2))
    }
}
for name, fit in [("plain network", plain_fit), ("PINN", pinn_fit)]:
    model = fit(times[:n_seen], values[:n_seen])
    misses = model.predict(times[n_seen:]) - values[n_seen:]
    held_back_errors[name] = {"error on held-back measurements": np.sqrt(np.mean(misses**2))}
pd.DataFrame(held_back_errors).T.round(3)

# %% [markdown]
# ## Train on all measurements and predict to T_MAX

# %%
plain_model = plain_fit(times, values)
pinn_model = pinn_fit(times, values)
grid = np.linspace(times.min(), CONFIG["T_MAX"], 400)

fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(grid, plain_model.predict(grid), "--", color="tab:orange", label="plain network")
ax.plot(grid, pinn_model.predict(grid), color="tab:blue", linewidth=2, label="PINN")
ax.scatter(times, values, color="black", zorder=5, label="measurements")
ax.axvspan(times.min(), times.max(), color="gray", alpha=0.15)
ax.set(xlabel=CONFIG["TIME"], ylabel=CONFIG["VALUE"])
ax.set_title("Shaded: the measured range. To its right the models predict")
ax.legend()
plt.show()

for name, value in pinn_model.unknowns.items():
    print(f"learned {name}: {value:.3f} (rough: rerun with other seeds to see its spread)")

# %% [markdown]
# ## Next steps
#
# * Rerun with two or three values of `PHYSICS_WEIGHT`. A result that moves a lot with
#   the weight is not settled.
# * If you know the exact formula of the solution, fit it with
#   `scipy.optimize.curve_fit` instead, and compare. A simple fit that matches the PINN
#   is the better choice.
# * A learned unknown varies between [seeds](../../docs/glossary.md#data-and-set-up),
#   the numbers that fix each random start. Pass `seed=` to `pinn.fit` with two or three
#   values and report the range.
