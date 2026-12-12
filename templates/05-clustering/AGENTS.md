# 05 Clustering

## Use this when
You want to find natural groups in your data, with no target to predict.
Example: "Are there distinct kinds of employees in our workforce data?"

## Your data needs
- One row per case, and numeric columns that describe the cases. Leave categories out, or use them afterward to describe the groups.
- Enough cases to compare the groups on fresh rows and describe each group without identifying individuals.

## Steps
1. Pick a template.
   | Your situation | Template |
   |---|---|
   | Find groups with k-means | `segmentation` |
   | Not sure which method fits | `compare_clustering` (scores four methods with `compare_methods`) |
2. Run `uv run dskit new 05-clustering/<template> projects/<name>` and fill in `CONFIG` (the feature list).
   Keep comparison labels separate and agree on how to handle gaps before turning on `DROP_INCOMPLETE`.
3. Put the features on one scale with `dskit.cluster.segmentation.scale_frame`, since [k-means](../../docs/glossary.md#patterns-time-and-text) groups by distance and a column with big numbers would decide the groups alone.
4. Choose k, the number of groups, two ways: `elbow_data` and `elbow_plot`, then `silhouette_by_k`. The [silhouette](../../docs/glossary.md#patterns-time-and-text), from -1 to 1, compares each row's distance to its own group and the next one.
5. Fit `kmeans_clusters` (each row joins the nearest of k center points), then describe each group with `cluster_profile` and `profile_vs_overall`.
6. Compare with shuffled columns, which break links between columns while keeping each column's distribution.
   Compare with a second method, `hierarchical_linkage` and `cut_tree`, using `cross_tab` and `best_match_overlap`.
   Check whether the groups hold up on fresh data.
7. Draw a 2D map with `pca_cluster_scatter` and name each group from its profile.

## A good result looks like
- Compare separation with several shuffles and report the spread.
  In [workforce segments](../../examples/05-clustering/workforce-segments/), even shuffled columns score 0.28.
  No single score proves that the groups are useful.
- [Stability](../../docs/glossary.md#patterns-time-and-text) higher on your data than on shuffled columns.
- Groups you can describe in one sentence each, none with only a handful of rows.
- Suspicious: clusters that only split one feature (high income / low income), or that change completely with a different [seed](../../docs/glossary.md#data-and-set-up) (the random starting point).

## Watch out for
- [Clustering always returns groups](../../docs/pitfalls.md#clustering-always-returns-groups) and [Number of groups treated as a fact](../../docs/pitfalls.md#number-of-groups-treated-as-a-fact)
- [Groups that change when the seed changes](../../docs/pitfalls.md#groups-that-change-when-the-seed-changes)
- [Correlation read as causation](../../docs/pitfalls.md#correlation-read-as-causation): clusters describe, they do not explain.
- [Too little data for the model](../../docs/pitfalls.md#too-little-data-for-the-model)
- Ask the `fit-auditor` and `stats-skeptic` reviewers (in `ai/agents/`) to check the work.
