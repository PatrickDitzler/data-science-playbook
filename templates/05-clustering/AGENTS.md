# 05 Clustering

## Use this when
You want to find natural groups in your data, with no target to predict.
Example: "Are there distinct kinds of employees in our workforce data?"

## Your data needs
- One row per case, and numeric columns that describe the cases. Turn categories into numbers first.
- At least a few hundred rows. Use a handful of meaningful features rather than dozens.
- No target. If you have one, you probably want classification instead.

## Steps
1. Run `uv run dskit new 05-clustering/segmentation projects/<name>` and fill in `CONFIG` (the feature list).
   Not sure which method fits? `compare_clustering` scores four methods (`compare_methods`).
2. Put the features on one scale with `dskit.cluster.segmentation.scale_frame`. K-means groups by
   distance, so a column with big numbers would decide the groups alone.
3. Choose k, the number of groups, two ways: `elbow_data` and `elbow_plot`, then `silhouette_by_k`.
   Silhouette compares each row's distance to its own group and the next one. It runs from -1 to 1.
4. Fit `kmeans_clusters` (each row joins the nearest of k centre points). Describe each group with `cluster_profile` and `profile_vs_overall`.
5. Check the groups beat shuffled columns (each column mixed up on its own, so no groups remain).
   Then compare with a second method, `hierarchical_linkage` and `cut_tree`, using `cross_tab`
   and `best_match_overlap`. Agreement shows the split does not depend on one method, not that it is real.
6. Draw them on a 2D map with `pca_cluster_scatter`.
7. Give each cluster a plain-language name from its profile.

## A good result looks like
- Silhouette above about 0.25 (higher means better separated groups). This is needed but not enough:
  shuffled columns, which hold no groups, score 0.28 in `examples/05-clustering/workforce-segments/`.
- Silhouette about 0.1 above shuffled columns or more (0.31 against 0.28 is too close).
- Stability higher on your data than on shuffled columns.
- Groups you can describe in one sentence each, none with only a handful of rows.
- Suspicious: clusters that only split one feature (high income / low income), or that change
  completely with a different seed (the random starting point).

## Watch out for
- [Clustering always returns groups](../../docs/pitfalls.md#clustering-always-returns-groups) and [Number of groups treated as a fact](../../docs/pitfalls.md#number-of-groups-treated-as-a-fact)
- [Groups that change when the seed changes](../../docs/pitfalls.md#groups-that-change-when-the-seed-changes)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation): clusters describe, they do not explain.
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model)
- Ask the `fit-auditor` and `stats-skeptic` reviewers (in `ai/agents/`) to check the work.
