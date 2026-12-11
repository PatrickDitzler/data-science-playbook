# Finding rare forest plots with an autoencoder, and two simpler methods

This example scores how unusual each row of a table looks, three ways; it does not say why a row is unusual or whether it is an error.
It asks whether a neural network finds unusual rows better than two simple methods, with no labels to learn from.
It hides 1 cottonwood or willow plot in every 100 forest plots and lets three methods score every plot for how unusual it looks.
Labels are used only at the end, to count who finds more, as the [notebook](notebook.ipynb) shows in detail.

## What you'll learn
- How an autoencoder, a network that squeezes each row through a narrow middle layer and rebuilds it, flags rows it rebuilds badly.
- How PCA rebuild error does the same with straight lines, and how an isolation forest scores how quickly random splits cut a row off.
- How to compare unsupervised methods with a small labeled set: count the known anomalies among each method's highest scores.
- Why you repeat the comparison on several samples before you trust a winner.
- How to see what kind of "unusual" each method catches.

## Result
**Which method finds the most rare plots depends on how the columns are scaled.**
With every column put on one scale (z-scored), the isolation forest finds 39.8% of the rare plots among its top k on average, over three samples of 20,000 plots, where k is their number.
The autoencoder finds 28.2%, PCA 11.7%, and random order about 1%.
With the 0/1 flag columns left unscaled and the other columns scaled by median and interquartile range, PCA finds 101, 130, and 134 rare plots in the three samples, against 58, 72, and 112 for the forest.
That check uses the labels, so it shows the ranking is fragile, not which scaling is right.
The forest and the autoencoder catch mostly different plots, so checking both sets of flags finds more than either alone.

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Covertype from the [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/31/covertype) (Blackard, 1998; CC BY 4.0), downloaded on first use by `uv run poe fetch --only covertype`.
- Templates: `12-anomaly-detection/autoencoder_anomalies` (all three methods) and `12-anomaly-detection/anomaly_detection` (the isolation forest, and checking flags by hand).
- Run: [run an example](../../../docs/commands.md#run-an-example) shows how to open this notebook, run it in full, or check it in FAST mode.

## Terms
[anomaly detection and isolation forest](../../../docs/glossary.md#patterns-time-and-text), [autoencoder and rebuild error](../../../docs/glossary.md#patterns-time-and-text), [PCA](../../../docs/glossary.md#patterns-time-and-text), [neural network and epoch](../../../docs/glossary.md#patterns-time-and-text), [baseline](../../../docs/glossary.md#splitting-and-validation), [average precision](../../../docs/glossary.md#scores-for-predicting-categories), [early stopping](../../../docs/glossary.md#fitting), [seed](../../../docs/glossary.md#data-and-set-up), [stand-in data](../../../docs/glossary.md#data-and-set-up), [FAST mode](../../../docs/glossary.md#data-and-set-up)
