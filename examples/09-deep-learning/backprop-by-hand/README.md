# Backpropagation by hand: a tiny network, one derivative at a time

Libraries such as Keras train a neural network inside one call, so you never see how it learns from its mistakes.
This example trains a tiny network (3 inputs, 2 hidden units, 1 output) and writes out by name every gradient it needs.
It then rewrites the same method with arrays and checks both versions, as the [notebook](notebook.ipynb) shows step by step.
This is an optional deep dive: it shows how a method works inside, and you do not need it to use the templates.

## What you'll learn
- How a neural network, a chain of simple sums with adjustable weights, turns inputs into a prediction (the forward pass).
- How backpropagation uses the chain rule to find each weight's gradient: which way, and how far, to nudge it to shrink the error.
- How to check a gradient with a finite difference: nudge one weight up and down and watch the loss, the error the network shrinks.
- How gradient descent updates the weights one sample at a time.
- Why a network that fits its training range can still fail on extrapolation, predicting beyond that range.

## Result
**The hand-written gradients are right, and the trained network fits its training range but not wider inputs.**
All 11 chain-rule gradients agree with finite differences to within 3e-10, and training for 100 epochs lowers the mean squared error from 0.110 in the first epoch to 0.00059.
On fresh points from the training range the mean squared error is 0.0016, against 0.062 on points spread twice as wide, about 40 times higher.
On the same fresh points, always predicting the mean of the training targets scores 0.79, so the network beats that baseline by a wide margin.
The network was trained once, from one set of starting weights, on data generated from a known formula.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: generated in the notebook from the known formula `y = tanh(x1 - x2) + 0.5 * x3`, so nothing to download.
- Template: none, because the method is for learning; for real networks use [`templates/04-classification/keras_tabular_classifier.py`](../../../templates/04-classification/keras_tabular_classifier.py).
- Library: `src/dskit/deep/backprop.py` (named-parameter and array versions, tested equal in `tests/unit/test_deep.py`)
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[neural network and epoch](../../../docs/glossary.md#patterns-time-and-text), [derivative](../../../docs/glossary.md#patterns-time-and-text), [loss](../../../docs/glossary.md#fitting), [extrapolation](../../../docs/glossary.md#patterns-time-and-text), [FAST mode](../../../docs/glossary.md#data-and-set-up)
