# Backpropagation by hand: a tiny network, one derivative at a time

How does a neural network learn from its mistakes? Libraries such as Keras hide the answer
inside one call. Working it through once by hand makes later training problems much easier
to understand.

This example trains a tiny neural network: 3 inputs, 2 hidden tanh units, 1 output. It
writes out by name every gradient the network needs. A gradient says which way, and how
far, to nudge each weight to shrink the error. Backpropagation is the method that computes
them. Then the example rewrites the same method with matrices. It checks that both versions
agree with each other and with gradients measured numerically.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** made-up inputs with a known target formula, generated in the notebook.
* **Techniques:** forward pass, chain rule, finite-difference gradient check,
  gradient descent.
* **Library:** `src/dskit/deep/backprop.py` (named-parameter and array versions, tested
  equal in `tests/unit/test_deep.py`)

This quick run only checks that the notebook works, with fewer training steps.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k backprop-by-hand
```
