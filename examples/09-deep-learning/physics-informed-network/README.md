# Predicting past the data with a physics-informed neural network

You have ten noisy measurements of the start of a motion. Can a model tell you what
happens next? A plain neural network only copies the data. Once the measurements stop,
it has nothing to go on. A physics-informed neural network (PINN) also pays a penalty
for breaking an equation you know. That keeps it sensible where there is no data.

This example compares three models on a damped swing, such as a pendulum slowed by
friction. The models are a plain network, a curve fit that knows the exact formula, and
a PINN. The PINN also learns the friction as a hidden number. The last part shows where
the method breaks.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** simulated in the notebook, so every model can be checked against the truth.
* **Techniques:** a physics penalty in the loss, automatic differentiation, learning an
  unknown number in an equation, a curve-fit baseline, a physics weight sweep.
* **Template:** [`templates/09-deep-learning/physics_informed_network.py`](../../../templates/09-deep-learning/physics_informed_network.py)
* **Library:** `src/dskit/deep/pinn.py` (tested in `tests/unit/test_pinn.py`)
* **App page:** "Physics-informed network", with sliders and a retrain button.

This quick run only checks that the notebook works, with fewer training steps.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k physics-informed-network
```
