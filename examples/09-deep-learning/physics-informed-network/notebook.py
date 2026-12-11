# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Predicting past the data with a physics-informed neural network
#
# You have ten noisy measurements of the start of a motion, and you want to know what
# happens next. A model that only copies the data has nothing to go on once the
# measurements stop. But often you know the rule the motion follows, from physics. This
# notebook tests whether giving a network that rule lets it predict beyond the data.
#
# A neural network is a flexible formula with many numbers (weights). Training adjusts
# the weights until the output matches the data. Training makes one number smaller, the
# loss, which measures how wrong the network is. A plain network's loss is its error on
# the measurements. A physics-informed neural network (PINN) adds a penalty to its loss.
# The penalty grows the further its curve is from obeying a known equation. It is
# checked at many times with no measurement, so it guides the curve where data is
# missing. Predicting outside the range of the data is called extrapolation.
#
# **The motion:** a swinging pendulum or a weight on a spring, slowed by friction (a
# damped oscillator). It follows one short equation and has an exact answer, so every
# model can be checked against the truth.
#
# **Data:** simulated. Ten measurements come from the exact answer plus random noise.
# With real data you never know the true curve, so you could not tell which model is
# right. That is why the data here is simulated.
#
# The network is small, so a full run takes about a minute and a half on a CPU.

# %%
# Stop here with the install command if the libraries this notebook needs are missing.
# PyTorch comes with the "transformers" extra.
from dskit.extras import require

require("transformers")

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares

from dskit import device, settings
from dskit.deep import pinn

DEVICE = device.pick("auto", "torch")  # DSKIT_DEVICE overrides "auto"
pd.set_option("display.precision", 3)

# %% [markdown]
# ## The rule the motion follows
#
# In words: acceleration, plus friction times speed, plus stiffness times position,
# always adds up to zero. Friction slows the swing. Stiffness
# pulls it back to the middle. An equation like this, which links a quantity to how fast
# it changes, is a differential equation. Speed is the first derivative of position (its
# rate of change). Acceleration is the second derivative (the rate of change of speed).
#
# **The detail:** with position $u(t)$: $\ddot u + \mu \dot u + \omega^2 u = 0$. Here
# $\mu$ is the friction and $\omega$ sets how fast it swings. The network's derivatives
# come from automatic differentiation. PyTorch works them out exactly from the network's
# formula, with no rounding from small steps.
#
# The settings below fix the truth. The swing starts at position 1, at rest. It swings
# about three times a second (`OMEGA` 20). It loses most of its swing within a second
# (`FRICTION` 4). The measurements cover only the first 0.36 seconds, about one swing.
# The models must predict up to 1 second. The start (position 1, at rest) is not given
# to any model as a rule. They see it only through the first measurement.

# %%
OMEGA = 20.0  # how fast it swings, in radians per second
FRICTION = 4.0  # how fast the swing dies away
T_LAST = 0.36  # the last measured time, in seconds
T_END = 1.0  # predict up to here
N_POINTS, NOISE = 10, 0.05
STEPS = settings.pick(300, 10_000)  # training steps (FAST mode uses few)
SEEDS = settings.pick([0], [0, 1, 2])  # starting points for the random weights
PHYSICS_WEIGHT = 10.0  # how much the physics penalty counts against the data error

data = pinn.measurements(N_POINTS, NOISE, T_LAST, OMEGA, FRICTION, seed=settings.SEED)
times = np.linspace(0, T_END, 400)
truth = pinn.damped_oscillator(times, OMEGA, FRICTION)
equation = pinn.oscillator_equation(OMEGA)  # the friction is learned, not given
print(f"{len(data)} measurements from 0 to {T_LAST} s, noise standard deviation {NOISE}")
data.round(3).T

# %% [markdown]
# ## Four models
#
# 1. **A plain network**, trained on the ten points only.
# 2. **A curve fit that already knows the formula.** A damped swing has a known shape: a
#    wave that shrinks over time. Fitting that shape is the honest comparison. If you
#    know the exact formula, you do not need a PINN. The fit starts from the true
#    `OMEGA`, as the PINN's equation uses it too.
# 3. **A numerical solver.** This is the usual method when you know the equation but not
#    its solution. `scipy.integrate.solve_ivp` steps through the equation from a starting
#    position and speed, and `scipy.optimize.least_squares` moves those two numbers and
#    the friction until the curve fits the measurements. It knows what the PINN knows:
#    the equation and `OMEGA`, but not the friction.
# 4. **The PINN**: the same network as 1, with the physics penalty added. It knows the
#    equation, but not its solution and not the friction. It learns the friction as one
#    more number, starting from a guess of 1.
#
# Both networks train from the same three seeds (starting points for the random
# weights), with the same settings. That shows how much each result moves. "Predict
# zero", a flat line at the middle, is the bar every model must beat.


# %%
def solve_swing(start_position, start_speed, friction, at_times):
    """Step through the swing equation numerically and return the position at each time."""

    def rates(_, state):
        position, speed = state
        return [speed, -friction * speed - OMEGA**2 * position]

    solved = solve_ivp(
        rates, (0.0, float(np.max(at_times))), [start_position, start_speed], t_eval=at_times,
        rtol=1e-8, atol=1e-10,
    )  # fmt: skip
    return solved.y[0]


def solver_misses(guess):
    return solve_swing(*guess, data["time"].to_numpy()) - data["position"].to_numpy()


# Start from the first measurement, at rest, with the same friction guess as the PINN.
solver_fit = least_squares(solver_misses, x0=[data["position"].iloc[0], 0.0, 1.0])
solver_friction = solver_fit.x[2]

plain = {
    seed: pinn.fit(
        data["time"], data["position"], t_max=T_END, steps=STEPS, seed=seed, device=DEVICE
    )
    for seed in SEEDS
}
formula, formula_params = pinn.formula_fit(data["time"], data["position"], omega_guess=OMEGA)
physics = {
    seed: pinn.fit(
        data["time"],
        data["position"],
        equation=equation,
        physics_weight=PHYSICS_WEIGHT,
        t_max=T_END,
        unknowns={"friction": 1.0},
        steps=STEPS,
        seed=seed,
        device=DEVICE,
    )
    for seed in SEEDS
}
predictions = {
    "predict zero": np.zeros_like(times),
    "curve fit (knows the formula)": formula(times),
    "numerical solver (knows the equation)": solve_swing(*solver_fit.x, times),
}
for seed, fitted in plain.items():
    predictions[f"plain network, seed {seed}"] = fitted.predict(times)
for seed, fitted in physics.items():
    predictions[f"PINN, seed {seed}"] = fitted.predict(times)
errors = pinn.error_table(truth, predictions, times, T_LAST)
errors

# %% [markdown]
# The table shows the root mean squared error (RMSE). It is the typical size of a miss,
# in the same units as position. The swing starts at 1, so an error of 0.1 is a tenth of
# the starting swing.

# %%
first_seed = SEEDS[0]
fig, ax = plt.subplots(figsize=(10, 4.5))
ax.plot(times, truth, color="black", linewidth=2.5, label="truth")
shown = [f"plain network, seed {first_seed}", "curve fit (knows the formula)",
         f"PINN, seed {first_seed}"]  # fmt: skip
styles = [("tab:orange", "--"), ("tab:green", ":"), ("tab:blue", "-")]
for name, (color, line_style) in zip(shown, styles, strict=True):
    ax.plot(times, predictions[name], color=color, linestyle=line_style, linewidth=2, label=name)
ax.scatter(data["time"], data["position"], color="black", zorder=5, label="measurements")
ax.axvspan(0, T_LAST, color="gray", alpha=0.15)
ax.set(xlabel="time (seconds)", ylabel="position", ylim=(-1.6, 1.6))
ax.set_title("Inside the shaded part the models see data; to its right they predict")
ax.legend(loc="lower right")
plt.show()

# %% [markdown]
# ## Find a hidden number: the friction
#
# Each PINN above learned the friction while it fitted the data. If the estimate lands
# near the true 4, the network has estimated a number nobody measured directly. The
# curve fit gives an estimate too: its decay rate is half the friction. The numerical
# solver fitted the friction directly.

# %%
estimates = pd.Series({seed: fitted.unknowns["friction"] for seed, fitted in physics.items()})
print(f"true friction {FRICTION}; PINN estimate {estimates.mean():.2f} on average, "
      f"from {estimates.min():.2f} to {estimates.max():.2f}")  # fmt: skip
print(f"the curve fit's decay rate gives {2 * formula_params[1]:.2f}")
print(f"the numerical solver gives {solver_friction:.2f}")
estimates.rename_axis("seed").to_frame("friction estimate")

# %% [markdown]
# ## Where it breaks
#
# The physics weight sets how much the equation counts against the data. Too low, and
# the network ignores the equation. Too high, and it ignores the data: a flat line at
# zero obeys the equation perfectly. A harder problem also hurts. A faster swing packs
# more waves into the same time, with the same ten measurements. Each case trains once,
# from the first seed, so read only gaps larger than the spread between seeds above.

# %%
cases = {
    "weight too low (0.001)": (0.001, OMEGA),
    "weight too high (1000)": (1000.0, OMEGA),
    "faster swing (OMEGA 40)": (PHYSICS_WEIGHT, 40.0),
}
rows = {f"weight {PHYSICS_WEIGHT:g} (as above)": errors.loc[f"PINN, seed {first_seed}"]}
for name, (weight, omega) in cases.items():
    case_data = pinn.measurements(N_POINTS, NOISE, T_LAST, omega, FRICTION, seed=settings.SEED)
    case_fit = pinn.fit(
        case_data["time"],
        case_data["position"],
        equation=pinn.oscillator_equation(omega),
        physics_weight=weight,
        t_max=T_END,
        unknowns={"friction": 1.0},
        steps=STEPS,
        seed=first_seed,
        device=DEVICE,
    )
    case_truth = pinn.damped_oscillator(times, omega, FRICTION)
    case_errors = pinn.error_table(case_truth, {name: case_fit.predict(times)}, times, T_LAST)
    rows[name] = case_errors.iloc[0]
breaks = pd.DataFrame(rows).T

# Predicting zero misses by the size of the true swing itself.
is_beyond = times > T_LAST
omegas = [OMEGA, *(omega for _, omega in cases.values())]
zero_errors = []
for omega in omegas:
    true_beyond = pinn.damped_oscillator(times[is_beyond], omega, FRICTION)
    zero_errors.append(np.sqrt(np.mean(true_beyond**2)))
breaks["predict zero, beyond the data"] = zero_errors
breaks

# %% [markdown]
# ## Findings
#
# * **The plain network fails past the data.** Its error beyond the data is 0.819,
#   0.804, and 0.750 for three seeds, against 0.197 for predicting zero. That is about
#   four times worse than a flat line at the middle, from every seed.
# * **The PINN follows the truth past the data, but how well depends on the seed.** Its
#   error beyond the data is 0.009, 0.086, and 0.022 for three seeds, with the same
#   data, against 0.197 for predicting zero. Even the worst seed misses by less than
#   half as much as predicting zero. Read one run as rough.
# * **The curve fit that knows the formula does as well or better.** Its error beyond
#   the data is 0.007, against 0.009 to 0.086 for the PINN and 0.197 for predicting
#   zero. If you know the exact formula, fit it.
# * **A numerical solver does as well as the curve fit without the formula.** It knows
#   only the equation, as the PINN does, and its error beyond the data is 0.007, below
#   every PINN seed (0.009 to 0.086). So when you know the equation but not its
#   solution, try a solver first. A PINN is worth trying only where stepping through
#   the equation is hard, and no such case is tested here.
# * **The PINN finds the hidden friction roughly, and the other two find it better.**
#   The true value is 4.0. Three seeds give 4.51 on average, from 4.10 to 5.15. The
#   curve fit gives 3.90 and the numerical solver 3.91. All come from one draw of ten
#   noisy points, so other data would move them.
# * **Too low a physics weight loses the benefit of the equation.** At 0.001 the error
#   beyond the data is 0.183, against 0.197 for predicting zero and 0.009 at weight 10.
#   So the network barely beats a flat line. Each case trains once, from one seed.
# * **Too high a physics weight makes the network ignore the data.** At 1000 the network
#   flattens toward zero, with an error of 0.537 inside the data, against 0.538 for
#   predicting zero. Beyond the data it does no better than zero (0.197). A flat line at
#   zero obeys the equation perfectly, so a heavy weight pulls the curve there.
# * **A harder problem costs accuracy.** A swing twice as fast gives 0.155 beyond the
#   data, against 0.208 for predicting zero. It still beats a flat line, but by far less
#   than the 0.009 at the original speed. Each case trains once, from one seed.
#
# **When a PINN is worth it:** few measurements, a trusted equation that a numerical
# solver cannot step through, and a question beyond the data or about an unmeasured
# number. **When it is not:** plenty of data, no trusted equation, an exact formula you
# can fit directly, or an equation a solver handles, as here. Always compare it with a
# simple fit. Here the truth scores each physics weight. With real data you do not have
# it. Hold back your last measurements and score the weights on those, as the template
# does.
#
# **Limits:** the data is simulated and the equation is exactly right. Real measurements
# follow an equation only approximately, and then the PINN inherits that error.
#
# ## Reuse
#
# * Template: `templates/09-deep-learning/physics_informed_network.py`. Put your own
#   measurements and your own equation in its `CONFIG` cell.
# * Functions: `dskit.deep.pinn.fit`, `physics_error`, `formula_fit`, `error_table`,
#   `measurements`, `damped_oscillator`, `oscillator_equation`.
# * App page: "Physics-informed network", with sliders for the data, the noise, and the
#   physics weight.
