"""A small physics-informed neural network (PINN) for one measured quantity over time.

A plain network learns only from the measurements. A PINN also pays a penalty when its
curve breaks a known equation, at many time points with no measurement. That penalty
keeps it sensible past the last measurement, and it can learn an unknown number in the
equation, such as a friction value, from the data.

The equation is a plain Python function ``equation(t, u, du, d2u, **unknowns)``. It gets
the time, the network's value, its first and second derivative (rate of change, and rate
of change of the rate), and any unknowns. It returns how far the equation is from
balancing: 0 means the curve obeys it exactly.

Uses PyTorch, which comes with the ``transformers`` extra.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import torch

from dskit import settings

Equation = Callable[..., torch.Tensor]


def damped_oscillator(t, omega: float = 20.0, friction: float = 4.0) -> np.ndarray:
    """Return the exact position of a damped spring or pendulum that starts at 1, at rest.

    It obeys ``acceleration + friction * speed + omega**2 * position = 0``. ``omega`` sets
    how fast it swings (radians per second) and ``friction`` how fast the swing dies away.
    Needs ``omega`` above 0 and ``friction < 2 * omega``, so it still swings.
    """
    if omega <= 0 or friction >= 2 * omega:
        raise ValueError(
            f"omega is {omega} and friction is {friction}, but this formula only holds for a "
            "swing: omega above 0 and friction below 2 * omega. With more friction the "
            "spring creeps back without swinging. Lower friction or raise omega."
        )
    t = np.asarray(t, dtype=float)
    decay = friction / 2
    swing = np.sqrt(omega**2 - decay**2)
    return np.exp(-decay * t) * (np.cos(swing * t) + decay / swing * np.sin(swing * t))


def oscillator_equation(omega: float = 20.0, friction: float = 4.0) -> Equation:
    """Return the damped spring as an equation for ``fit``, with known or learned friction.

    ``friction`` is used unless ``fit`` learns it as an unknown. The result is divided by
    ``omega**2``, so it is about the size of a position error and one physics weight
    suits fast and slow swings alike.
    """
    known = friction

    def equation(t, u, du, d2u, friction=known):
        return (d2u + friction * du + omega**2 * u) / omega**2

    return equation


def measurements(
    n: int = 10,
    noise: float = 0.05,
    t_last: float = 0.36,
    omega: float = 20.0,
    friction: float = 4.0,
    seed: int = settings.SEED,
) -> pd.DataFrame:
    """Return simulated measurements of the damped oscillator: evenly spaced times, plus noise.

    The noise is normal (bell-shaped) with standard deviation ``noise``. Simulated data
    lets you compare every model with the known truth.
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, t_last, n)
    position = damped_oscillator(t, omega, friction) + rng.normal(0, noise, n)
    return pd.DataFrame({"time": t, "position": position})


class _Network(torch.nn.Module):
    """A small tanh network that first rescales time to run from 0 to 1.

    tanh works best on inputs near 0 to 1, so time stamps such as 1000 to 1060 seconds
    are rescaled here. The rescaling is part of the network, so its derivatives stay in
    the original time units.
    """

    def __init__(self, width: int, seed: int, start: float, end: float):
        super().__init__()
        torch.manual_seed(seed)
        self.start, self.span = start, max(end - start, 1e-12)
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(1, width),
            torch.nn.Tanh(),
            torch.nn.Linear(width, width),
            torch.nn.Tanh(),
            torch.nn.Linear(width, width),
            torch.nn.Tanh(),
            torch.nn.Linear(width, 1),
        )

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """Return the network's value at each time in the column ``t``."""
        return self.layers((t - self.start) / self.span)


def physics_error(curve, equation: Equation, t: torch.Tensor, **unknowns) -> torch.Tensor:
    """Return the mean squared imbalance of ``equation`` along ``curve`` at the times ``t``.

    ``curve`` is any function from a column of times to values: a network or an exact
    formula written with torch. The curve must bend: a constant or a straight line has no
    second derivative for torch to follow, so it stops with an error. Near 0 means the
    curve obeys the equation.
    """
    t = t.detach().clone().requires_grad_(True)
    u = curve(t)
    du = torch.autograd.grad(u, t, torch.ones_like(u), create_graph=True)[0]
    d2u = torch.autograd.grad(du, t, torch.ones_like(du), create_graph=True)[0]
    return (equation(t, u, du, d2u, **unknowns) ** 2).mean()


@dataclass
class Fit:
    """A trained network, the unknowns it learned, and the loss at each step."""

    model: torch.nn.Module
    device: str
    unknowns: dict[str, float] = field(default_factory=dict)
    losses: list[float] = field(default_factory=list)

    def predict(self, t) -> np.ndarray:
        """Return the network's value at each time in ``t``."""
        grid = torch.tensor(np.asarray(t, dtype=np.float32).reshape(-1, 1), device=self.device)
        with torch.no_grad():
            return self.model(grid).cpu().numpy().ravel()


def fit(
    t,
    u,
    *,
    equation: Equation | None = None,
    physics_weight: float = 1.0,
    t_max: float | None = None,
    unknowns: dict[str, float] | None = None,
    steps: int = 6000,
    width: int = 32,
    learning_rate: float = 1e-3,
    seed: int = settings.SEED,
    device: str = "cpu",
) -> Fit:
    """Train a small network on measurements ``(t, u)``, with or without the physics penalty.

    With ``equation=None`` or ``physics_weight=0`` it is a plain network. Otherwise the
    loss (the number training makes smaller) is the data error plus ``physics_weight``
    times the physics error at 100 evenly spaced times from the first measurement to
    ``t_max``. ``unknowns``
    names numbers in the equation to learn, with a starting guess each. The unknowns
    learn ten times faster than the network's weights (``learning_rate`` is the step size).
    """
    t_min = float(np.min(t))
    t_max = float(t_max if t_max is not None else np.max(t))
    model = _Network(width, seed, t_min, t_max).to(device)
    t_data = torch.tensor(np.asarray(t, dtype=np.float32).reshape(-1, 1), device=device)
    u_data = torch.tensor(np.asarray(u, dtype=np.float32).reshape(-1, 1), device=device)
    t_physics = torch.linspace(t_min, t_max, 100, device=device).reshape(-1, 1)
    learned = {
        name: torch.nn.Parameter(torch.tensor(float(start), device=device))
        for name, start in (unknowns or {}).items()
    }
    groups = [{"params": model.parameters(), "lr": learning_rate}]
    if learned:
        groups.append({"params": list(learned.values()), "lr": 10 * learning_rate})
    optimizer = torch.optim.Adam(groups)
    use_physics = equation is not None and physics_weight > 0
    losses = []
    threads = torch.get_num_threads()
    torch.set_num_threads(1)  # a network this small trains fastest on one CPU thread
    try:
        for _ in range(steps):
            optimizer.zero_grad()
            loss = ((model(t_data) - u_data) ** 2).mean()
            if use_physics:
                loss = loss + physics_weight * physics_error(model, equation, t_physics, **learned)
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    finally:
        torch.set_num_threads(threads)
    values = {name: float(parameter.detach().cpu()) for name, parameter in learned.items()}
    return Fit(model=model, device=device, unknowns=values, losses=losses)


def formula_fit(t, u, omega_guess: float = 20.0):
    """Fit the known shape of a damped swing to the measurements and return the fit.

    The shape is ``size * exp(-decay * t) * cos(speed * t + shift)``. If you know this
    formula, a curve fit is all you need, so it is the comparison to beat. Returns a
    function of time, and the four fitted numbers.
    """
    from scipy.optimize import curve_fit

    def shape(t, size, decay, speed, shift):
        return size * np.exp(-decay * t) * np.cos(speed * t + shift)

    start = [float(np.max(np.abs(u))), 1.0, omega_guess, 0.0]
    params, _ = curve_fit(shape, np.asarray(t), np.asarray(u), p0=start, maxfev=20000)
    return (lambda times: shape(np.asarray(times, dtype=float), *params)), params


def error_table(truth, predictions: dict[str, np.ndarray], t, t_last: float) -> pd.DataFrame:
    """Return the root mean squared error of each prediction inside and beyond the data.

    "Inside" means at or before ``t_last``, the last measured time.

    RMSE is the typical size of a miss, in the same units as the measurements.
    """
    t = np.asarray(t)
    inside, beyond = t <= t_last, t > t_last
    rows = {}
    for name, values in predictions.items():
        miss = np.asarray(values) - np.asarray(truth)
        rows[name] = {
            "error inside the data": float(np.sqrt(np.mean(miss[inside] ** 2))),
            "error beyond the data": float(np.sqrt(np.mean(miss[beyond] ** 2))),
        }
    return pd.DataFrame(rows).T
