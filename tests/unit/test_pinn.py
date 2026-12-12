"""The physics-informed network helper, on tiny settings."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from dskit.deep import pinn


def exact_torch(t, omega=20.0, friction=4.0):
    """The exact damped swing at times ``t``, as a torch tensor."""
    decay = friction / 2
    swing = (omega**2 - decay**2) ** 0.5
    return torch.exp(-decay * t) * (torch.cos(swing * t) + decay / swing * torch.sin(swing * t))


def test_exact_answer_obeys_the_equation():
    t = torch.linspace(0, 1, 50).reshape(-1, 1)
    error = pinn.physics_error(exact_torch, pinn.oscillator_equation(), t)
    assert error.item() < 1e-8
    wrong = pinn.physics_error(exact_torch, pinn.oscillator_equation(), t, friction=8.0)
    assert wrong.item() > 1e-3


def test_numpy_and_torch_answers_match():
    t = np.linspace(0, 1, 20)
    as_torch = exact_torch(torch.tensor(t)).numpy()
    assert np.allclose(pinn.damped_oscillator(t), as_torch)


@pytest.mark.parametrize(("omega", "friction"), [(1.0, 3.0), (1.0, 2.0), (0.0, 0.0), (-2.0, 1.0)])
def test_a_spring_that_cannot_swing_is_refused(omega, friction):
    with pytest.raises(ValueError, match="friction below 2 \\* omega"):
        pinn.damped_oscillator([0.0, 0.1], omega=omega, friction=friction)


def test_measurements_are_repeatable():
    first = pinn.measurements(n=5, seed=1)
    second = pinn.measurements(n=5, seed=1)
    assert list(first.columns) == ["time", "position"]
    assert first.equals(second)


@pytest.mark.parametrize("hold_back", [0, -1, 2, 3, 0.5])
def test_holdout_requires_training_and_check_rows(hold_back):
    with pytest.raises(ValueError, match="HOLD_BACK"):
        pinn.holdout_index([0, 1, 2], hold_back, 3)


def test_holdout_keeps_times_together_and_checks_horizon():
    assert pinn.holdout_index([0, 1, 2, 2], 2, 3) == 2
    with pytest.raises(ValueError, match="same time"):
        pinn.holdout_index([0, 1, 2, 2], 1, 3)
    with pytest.raises(ValueError, match="T_MAX"):
        pinn.holdout_index([0, 1, 2], 1, 1)


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"unknowns": {"friction": 1.0}}, "cannot learn"),
        (
            {
                "equation": pinn.oscillator_equation(),
                "unknowns": {"friction": 1.0},
                "physics_weight": 0,
            },
            "cannot learn",
        ),
        ({"physics_weight": -1}, "physics_weight"),
        ({"physics_weight": np.nan}, "physics_weight"),
        ({"steps": 0}, "whole step"),
        ({"learning_rate": 0}, "learning rate"),
        ({"t_max": 0.5}, "t_max"),
    ],
)
def test_bad_fit_settings_fail_before_training(monkeypatch, options, message):
    monkeypatch.setattr(pinn, "_Network", lambda *args: pytest.fail("unexpected network"))
    with pytest.raises(ValueError, match=message):
        pinn.fit([0, 1], [1, 0], **options)


@pytest.mark.parametrize(
    ("times", "values"),
    [([], []), ([0, 0], [1, 2]), ([0, 1], [1]), ([0, 1], [1, np.nan]), ([[0, 1]], [[1, 2]])],
)
def test_bad_measurements_fail_before_training(monkeypatch, times, values):
    monkeypatch.setattr(pinn, "_Network", lambda *args: pytest.fail("unexpected network"))
    with pytest.raises(ValueError):
        pinn.fit(times, values)


def test_physics_keeps_the_curve_closer_beyond_the_data():
    data = pinn.measurements()
    grid = np.linspace(0, 1, 200)
    truth = pinn.damped_oscillator(grid)
    plain = pinn.fit(data["time"], data["position"], steps=1500, seed=0)
    physics = pinn.fit(
        data["time"],
        data["position"],
        equation=pinn.oscillator_equation(),
        physics_weight=10.0,
        t_max=1.0,
        steps=1500,
        seed=0,
    )
    table = pinn.error_table(
        truth, {"plain": plain.predict(grid), "pinn": physics.predict(grid)}, grid, 0.36
    )
    assert table.loc["pinn", "error beyond the data"] < table.loc["plain", "error beyond the data"]


def test_unknown_is_learned_and_returned():
    data = pinn.measurements()
    result = pinn.fit(
        data["time"],
        data["position"],
        equation=pinn.oscillator_equation(),
        t_max=1.0,
        unknowns={"friction": 1.0},
        steps=200,
    )
    assert set(result.unknowns) == {"friction"}
    assert result.unknowns["friction"] > 1.0  # moved from the guess toward the true 4
    assert len(result.losses) == 200


def test_time_stamps_far_from_zero_give_the_same_fit():
    data = pinn.measurements()
    equation = pinn.oscillator_equation()
    shared = {"equation": equation, "physics_weight": 10.0, "steps": 50}
    near = pinn.fit(data["time"], data["position"], t_max=1.0, **shared)
    far = pinn.fit(data["time"] + 100, data["position"], t_max=101.0, **shared)
    times = np.linspace(0, 1, 20)
    assert np.allclose(near.predict(times), far.predict(times + 100), atol=1e-3)


def test_formula_fit_recovers_the_swing():
    data = pinn.measurements(noise=0.0)
    curve, _params = pinn.formula_fit(data["time"], data["position"])
    grid = np.linspace(0, 1, 50)
    assert np.max(np.abs(curve(grid) - pinn.damped_oscillator(grid))) < 0.05
