# Transfer learning to classes the network has never seen

Can a network trained on some kinds of object help you recognise kinds it has never seen?
If it can, you add new classes cheaply instead of training a whole image model again.
Reusing a trained network's learned features for a new task is called transfer learning.

This example trains a small image network (a convolutional neural network, or CNN) on
seven CIFAR-10 classes. It then cuts out the network's image-reading layers and freezes
them as a feature extractor: their weights no longer change. A new small classifier, the
"head", trained on those features, learns all ten classes. That includes the three the
first network never saw.

The example trains its own base network, so it can control which classes that network
saw. In real work you load a network pretrained on millions of images, such as one from
`keras.applications`, and reuse it the same way.

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** CIFAR-10 via `keras.datasets.cifar10` (downloaded on first use by
  `uv run poe fetch`). Quick test runs use a made-up stand-in with the same shapes.
* **Techniques:** a frozen feature extractor, a new classification head, and
  two baselines (raw pixels, an untrained extractor).
* **Template:** none. The Reuse section of the notebook describes the pattern to reuse.

This quick run only checks that the notebook works, on a made-up stand-in.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k transfer-learning
```
