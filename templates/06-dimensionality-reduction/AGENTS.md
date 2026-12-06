# 06 Dimensionality reduction

## Use this when
You have many numeric columns and want a 2D picture of the data, or fewer combined columns.
Example: "Plot all penguins by their body measurements and see if the species separate."

## Your data needs
- One row per case and several numeric columns. The template turns categories into 0/1 columns.
- An optional label column. It only colours the plot and is never an input.
- Any size from about 100 rows. t-SNE slows down above a few thousand.

## Steps
1. Run `uv run dskit new 06-dimensionality-reduction/embed_and_plot projects/<name>` and fill in `CONFIG`.
2. Prepare the columns with `dskit.tabular.pipelines.build_preprocessor`. PCA needs every column on one scale.
3. Fit PCA. It builds new combined columns, called components, that carry most of the variation.
   Read `dskit.reduce.pca.scree_plot` and `cumulative_variance_plot` to see how many you need.
4. Read the loadings table, the weight of each column in each component, to name what it measures.
5. Draw PCA and t-SNE pictures side by side with `embedding_scatter`. t-SNE places similar rows
   close together, but its distances between clusters mean little.
6. To learn the maths: `dskit.reduce.pca.pca_from_scratch` and `explained_variance_table`.

## A good result looks like
- You state the share of variation the first two components explain, even if it is low.
- Each kept component has a plain-language name from its loadings.
- Judge separation by the label's silhouette on the original columns, not in either picture.
  The silhouette (from -1 to 1) says how well the label's groups stand apart.
- Suspicious: one component explaining almost everything. This is usually an unscaled column.

## Watch out for
- Unscaled inputs: PCA then only finds the column with the largest units.
- In t-SNE, the gaps between clusters and their sizes mean little. Do not measure them.
  The picture also changes with `PERPLEXITY`, so try two or three values.
- [Target leakage](../../docs/pitfalls.md#target-leakage): fitting PCA with the label column included, or before a train/test split when the components feed a model ([Train/test contamination](../../docs/pitfalls.md#traintest-contamination)).
- If the components feed a model, ask the `leakage-auditor` reviewer (in `ai/agents/`) to check it.
