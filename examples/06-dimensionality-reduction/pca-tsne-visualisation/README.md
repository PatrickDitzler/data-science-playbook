# Can a flat picture show the three penguin species apart?

Squeezing many columns onto a flat scatter plot can make groups look clearer than they are.
This example reduces six penguin columns to two dimensions in two ways, and scores how well each picture separates the three species.
The [notebook](notebook.ipynb) has the detail.

## What you'll learn
- How to scale columns first, so one column measured in large units does not decide the picture alone.
- How [PCA](../../../docs/glossary.md#patterns-time-and-text) keeps the directions in which the data spreads most, and how to read its variance plots.
- How [t-SNE](../../../docs/glossary.md#patterns-time-and-text) keeps close neighbors close, and why distances between its clumps mean little.
- How the [silhouette score](../../../docs/glossary.md#patterns-time-and-text) of known labels measures separation, from -1 to 1.
- How the t-SNE [perplexity](../../../docs/glossary.md#patterns-time-and-text) setting, roughly how many neighbors each point keeps close, changes the result.

## Result
On the four body measurements, t-SNE draws the clearest picture, with a species silhouette of 0.64.
The same species score only 0.44 in the four columns it starts from, so the extra separation is in the drawing, not the data.
PCA keeps almost all of the real separation (0.43).
On all six columns, whether PCA or t-SNE scores higher depends on the perplexity setting.

## Terms
[PCA](../../../docs/glossary.md#patterns-time-and-text), [t-SNE](../../../docs/glossary.md#patterns-time-and-text), [silhouette score](../../../docs/glossary.md#patterns-time-and-text), [perplexity](../../../docs/glossary.md#patterns-time-and-text)

## Files and data
- Notebook: [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
- Data: Palmer penguins (Gorman, Williams, and Fraser, 2014; CC0), loaded through seaborn.
  `uv run poe fetch` downloads it.
- Template: [`templates/06-dimensionality-reduction/embed_and_plot.py`](../../../templates/06-dimensionality-reduction/embed_and_plot.py)

## Run it
```powershell
uv run poe test-notebooks -k pca-tsne-visualisation
```
