# Can a flat picture show the three penguin species apart?

A flat scatter plot is the quickest way to see whether a table holds distinct groups. But
squeezing many columns onto a page can make groups look clearer than they are. This
example tests how far you can trust such a picture.

It reduces six penguin columns to two dimensions with PCA (principal component analysis,
which keeps the directions of most spread) and t-SNE (which keeps close neighbours close).
It scores how well each picture separates the species with the silhouette
score (1 means fully separated, 0 means overlapping). It compares that with the same score
in the original columns. The methods never see the species labels.

On the four body measurements, t-SNE draws the clearest-looking picture. It does not make
the species more separable than the columns it starts from. On all six columns, whether
PCA or t-SNE scores higher depends on the t-SNE perplexity setting (roughly how many
neighbours each point tries to keep close).

* **Notebook:** [`notebook.ipynb`](notebook.ipynb) (with results) / [`notebook.py`](notebook.py) (code)
* **Data:** Palmer penguins (Gorman, Williams and Fraser, 2014; CC0), loaded through
  seaborn by `uv run poe fetch`.
* **Techniques:** scaling, PCA with variance plots, t-SNE maps, and how well known labels separate.
* **Template:** [`templates/06-dimensionality-reduction/embed_and_plot.py`](../../../templates/06-dimensionality-reduction/embed_and_plot.py)

This quick run only checks that the notebook works, on a made-up stand-in.
Its numbers are not results:

```powershell
uv run poe test-notebooks -k pca-tsne-visualisation
```
