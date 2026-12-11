# Predicting past the data with a physics-informed neural network

You have ten noisy measurements of the start of a motion, and you want to know what happens next.
This example compares four models on a damped swing, such as a pendulum slowed by friction.
The models are a plain network, a curve fit that knows the exact formula, a numerical solver that steps through the equation, and a physics-informed network that also learns the friction.
The last part shows where the method breaks, and the [notebook](notebook.ipynb) has the detail.
This is an optional deep dive: it shows how a method works inside, and you do not need it to use the templates, its own included.

## What you'll learn
- How a physics-informed neural network (PINN) adds a penalty to its loss, the number training shrinks, when its curve breaks a known equation.
- How a differential equation, one that links a quantity to its rate of change, can guide a model where there is no data.
- How automatic differentiation gives a network's rates of change exactly, with no rounding from small steps.
- How to learn an unknown number in an equation, here the friction, while fitting the data.
- How to compare with a baseline, a simple model to beat: here "predict zero", a curve fit, and a numerical solver.
- How the physics weight, the share the equation counts against the data, can make the method fail.

## Result
**The PINN follows the true motion past the data, where a plain network fails, but a curve fit and a numerical solver do as well or better.**
Beyond the data, the PINN's RMSE, the typical size of a miss, is 0.009, 0.086, and 0.022 for three seeds.
The plain network scores 0.819, 0.804, and 0.750 for the same seeds, and predicting zero scores 0.197.
The curve fit, which knows the exact formula, scores 0.007, and so does the numerical solver, which knows only the equation.
So fit the formula or use a solver when you can, and try a PINN only where neither works, a case this example does not test.
The data is simulated and the equation is exactly right, while real measurements follow an equation only approximately.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: simulated in the notebook, so every model can be checked against the truth, and nothing to download.
- Template: [`templates/09-deep-learning/physics_informed_network.py`](../../../templates/09-deep-learning/physics_informed_network.py)
- Library: `src/dskit/deep/pinn.py` (tested in `tests/unit/test_pinn.py`)
- App page: "Physics-informed network", with sliders and a retrain button.
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[PINN and extrapolation](../../../docs/glossary.md#patterns-time-and-text), [neural network](../../../docs/glossary.md#patterns-time-and-text), [loss](../../../docs/glossary.md#fitting), [derivative and differential equation](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [RMSE](../../../docs/glossary.md#scores-for-predicting-numbers), [seed](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
