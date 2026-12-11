"""Predict past a few noisy measurements with a plain network, a curve fit, and a PINN."""

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from charts import LINE_STYLES, chart_style, colors, palette, text_color
from guide import closing, controls, data_note, look_for, opening, results, tile

from dskit import settings
from dskit.extras import install_command, installed

OMEGA, FRICTION, T_LAST = 20.0, 4.0, 0.36  # the true swing, and the last measured time
WEIGHTS = [0.0, 0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]

opening("pinn")

if not installed("transformers"):
    st.info(
        "This page needs PyTorch, which the standard install leaves out because it is large. "
        f"Add it with `{install_command('transformers')}`, then restart the app."
    )
    closing("pinn")
    st.stop()

from dskit.deep import pinn  # needs PyTorch, checked above


@st.cache_data(show_spinner="Training the networks...", max_entries=32)
def train(n_measurements: int, noise: float, weight: float, t_end: float, fast: bool) -> dict:
    """Train both networks and the curve fit for one set of slider values."""
    data = pinn.measurements(n_measurements, noise, T_LAST, OMEGA, FRICTION, seed=settings.SEED)
    grid = np.linspace(0, t_end, 300)
    steps = 200 if fast else 2000
    shared_settings = {"t_max": t_end, "steps": steps, "learning_rate": 3e-3}

    plain = pinn.fit(data["time"], data["position"], **shared_settings)
    physics = pinn.fit(
        data["time"],
        data["position"],
        equation=pinn.oscillator_equation(OMEGA, FRICTION),
        physics_weight=weight,
        **shared_settings,
    )

    predictions = {"plain network": plain.predict(grid), "PINN": physics.predict(grid)}
    try:
        formula, _ = pinn.formula_fit(data["time"], data["position"], omega_guess=OMEGA)
        predictions["curve fit"] = formula(grid)
    except RuntimeError:  # too few or too noisy points for the fit to settle
        pass

    truth = pinn.damped_oscillator(grid, OMEGA, FRICTION)
    return {
        "data": data,
        "grid": grid,
        "truth": truth,
        "predictions": predictions,
        "errors": pinn.error_table(truth, predictions, grid, T_LAST),
    }


@st.cache_data(show_spinner="Learning the friction...", max_entries=32)
def find_friction(
    n_measurements: int, noise: float, weight: float, t_end: float, fast: bool
) -> float:
    """Train a PINN that learns the friction too, starting from a guess of 1."""
    data = pinn.measurements(n_measurements, noise, T_LAST, OMEGA, FRICTION, seed=settings.SEED)
    learned = pinn.fit(
        data["time"],
        data["position"],
        equation=pinn.oscillator_equation(OMEGA),
        physics_weight=max(weight, 0.01),
        t_max=t_end,
        unknowns={"friction": 1.0},
        steps=200 if fast else 5000,
    )
    return learned.unknowns["friction"]


with controls(), st.form("settings", border=False):
    data_column, model_column = st.columns(2, gap="medium")
    n_measurements = data_column.slider(
        "Number of measurements",
        min_value=4,
        max_value=30,
        value=10,
        help="How many measurements, evenly spread over the first 0.36 seconds.",
    )
    noise = data_column.slider(
        "Noise",
        min_value=0.0,
        max_value=0.2,
        value=0.05,
        step=0.01,
        help="How much random error each measurement has. The swing starts at 1.",
    )
    weight = model_column.select_slider(
        "Physics weight",
        options=WEIGHTS,
        value=10.0,
        format_func=lambda option: f"{option:g}",
        help="How much obeying the equation counts against fitting the measurements. "
        "0 turns the physics off.",
    )
    t_end = model_column.slider(
        "Predict up to (seconds)",
        min_value=0.5,
        max_value=1.5,
        value=1.0,
        step=0.1,
        help="How far past the last measurement the models must predict.",
    )
    st.form_submit_button("Retrain", icon=":material/refresh:", type="primary")
    data_note(
        "Simulated measurements of a swing slowed by friction, so the truth is known. "
        "Each setting trains in a few seconds and is remembered."
    )
    if settings.FAST:
        st.warning(
            "FAST mode is on, so the networks train for only 200 steps. "
            "The numbers on this page are not results."
        )

trained = train(n_measurements, noise, weight, t_end, settings.FAST)
errors = trained["errors"]["error beyond the data"]

with results():
    chart_tab, friction_tab = st.tabs(
        [
            ":material/show_chart: Predict past the data",
            ":material/search: Find the hidden friction",
        ]
    )
    with chart_tab:
        tile_columns = st.columns(len(errors))
        tile_notes = {
            "plain network": "Learns only from the points. Past them it has nothing to go on.",
            "PINN": "The same network, with a penalty for breaking the equation of the swing.",
            "curve fit": "Fits the exact formula of a damped swing. Best when you know it.",
        }
        for column, (name, value) in zip(tile_columns, errors.items(), strict=True):
            with column:
                tile(f"{name}: error beyond the data", f"{value:.3f}", tile_notes[name])
        if "curve fit" not in errors:
            st.caption("The curve fit could not settle on these measurements, so it is left out.")

        with chart_style():
            fig, ax = plt.subplots(figsize=(10, 4.5))
            ax.plot(
                trained["grid"], trained["truth"], color=text_color(), linewidth=2.5, label="truth"
            )
            for i, (name, values) in enumerate(trained["predictions"].items()):
                ax.plot(
                    trained["grid"],
                    values,
                    color=palette()[i],
                    linestyle=LINE_STYLES[i + 1],
                    linewidth=2,
                    label=name,
                )
            data = trained["data"]
            ax.scatter(
                data["time"], data["position"], color=text_color(), zorder=5, label="measurements"
            )
            ax.axvspan(0, T_LAST, color=colors()["borderColor"], alpha=0.35)
            ax.set(xlabel="time (seconds)", ylabel="position", ylim=(-1.6, 1.6))
            ax.set_title("Shaded: the measured part. To its right the models predict")
            ax.legend(loc="lower right")
            st.pyplot(fig)
            plt.close(fig)
        st.caption(
            "The solid line is the truth. Error is the root mean squared error (RMSE): the "
            "typical size of a miss past the last measurement. The swing starts at 1."
        )
    with friction_tab:
        st.markdown(
            "Pretend you do not know the friction, but still know how fast the swing goes back "
            "and forth. The PINN learns it as one more number while "
            "it fits the measurements, starting from a guess of 1. It uses your settings above. "
            "With the physics weight at 0 the friction cannot be learned, so it uses 0.01 then."
        )
        if st.button("Find the friction", icon=":material/search:"):
            estimate = find_friction(n_measurements, noise, weight, t_end, settings.FAST)
            estimate_column, truth_column = st.columns(2)
            with estimate_column:
                tile(
                    "Friction estimate",
                    f"{estimate:.2f}",
                    "Learned from the measurements and the equation together.",
                    delta=f"{estimate - FRICTION:+.2f} from the truth",
                    delta_color="off",
                )
            with truth_column:
                tile("True friction", f"{FRICTION:g}", "The value the measurements came from.")
            st.caption(
                "One training run gives one estimate. Another seed or more training moves it, "
                "so read it as rough. The worked example repeats it with three seeds."
            )

look_for("pinn")

closing("pinn")
