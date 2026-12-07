# Predicting past the data with a physics-informed neural network

You have ten noisy measurements of the start of a motion, and you want to know what happens next.
This example compares three models on a damped swing, such as a pendulum slowed by friction.
The models are a plain network, a curve fit that knows the exact formula, and a physics-informed network that also learns the friction.
The last part shows where the method breaks, and the [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How a [physics-informed neural network (PINN)](../../../docs/glossary.md#patterns-time-and-text) adds a penalty to its [loss](../../../docs/glossary.md#fitting), the number training shrinks, when its curve breaks a known equation.
- How a [differential equation](../../../docs/glossary.md#patterns-time-and-text), one that links a quantity to its rate of change, can guide a model where there is no data.
- How automatic differentiation gives a network's rates of change exactly, with no rounding from small steps.
- How to learn an unknown number in an equation, here the friction, while fitting the data.
- How to compare with a [baseline](../../../docs/glossary.md#splitting-and-validation), a simple model to beat: here "predict zero" and a curve fit.
- How the physics weight, the share the equation counts against the data, can make the method fail.

## Result
**The PINN follows the true motion past the data, where a plain network fails, but a curve fit that knows the formula does as well or better.**
Beyond the data, the PINN's [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), the typical size of a miss, is 0.009, 0.086, and 0.022 for three [seeds](../../../docs/glossary.md#data-and-set-up).
The plain network scores 0.566, and predicting zero scores 0.197.
The curve fit scores 0.007, so if you know the exact formula, fit it, and use a PINN when you know the equation but not its solution.
The data is simulated and the equation is exactly right, while real measurements follow an equation only approximately.

## Terms
[PINN and extrapolation](../../../docs/glossary.md#patterns-time-and-text), [neural network](../../../docs/glossary.md#patterns-time-and-text), [loss](../../../docs/glossary.md#fitting), [derivative and differential equation](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), [seed](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: simulated in the notebook, so every model can be checked against the truth, and nothing to download.
- Template: [`templates/09-deep-learning/physics_informed_network.py`](../../../templates/09-deep-learning/physics_informed_network.py)
- Library: `src/dskit/deep/pinn.py` (tested in `tests/unit/test_pinn.py`)
- App page: "Physics-informed network", with sliders and a retrain button.

## Run it

```powershell
uv run poe test-notebooks -k physics-informed-network
```
