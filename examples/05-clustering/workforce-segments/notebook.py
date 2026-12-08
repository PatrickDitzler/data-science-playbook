# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Splitting employees into segments for HR programs
#
# Can a workforce be split into a few groups that each need a different HR program?
# One program treats a 25-year-old new hire and a 50-year-old senior manager the same
# way. Groups that are real would let HR aim each program at the right people.
#
# This notebook splits employees into groups, called segments or clusters
# ([clustering](../../../docs/glossary.md#patterns-time-and-text)). It uses four
# numbers HR already holds for everyone: age, monthly income, last salary increase, and
# years at the company.
#
# Two methods run side by side: k-means and Ward hierarchical clustering. You compare
# the segments they find. Then you check whether the split is any clearer than one made
# on data with no groups. Each segment is described in plain terms that a program
# owner can use.
#
# The copy used here has its attrition column (who left) removed. So this notebook
# cannot say which segment is most at risk of leaving.
#
# **Data:** IBM HR Analytics Employee Attrition sample data. The 1,470 employees are
# fictional, created by IBM data scientists (also published on Kaggle). The data is not
# shared here. [FAST mode](../../../docs/glossary.md#data-and-set-up) uses [stand-in data](../../../docs/glossary.md#data-and-set-up) with the same columns.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.metrics import adjusted_rand_score, silhouette_score

from dskit import settings
from dskit.cluster.segmentation import (
    best_match_overlap,
    cluster_profile,
    cluster_sizes,
    compare_methods,
    cross_tab,
    cut_tree,
    dendrogram_plot,
    distance_summary,
    elbow_data,
    elbow_plot,
    hierarchical_linkage,
    kmeans_clusters,
    pca_cluster_scatter,
    profile_vs_overall,
    scale_frame,
    separation_ratios,
    silhouette_by_k,
    silhouette_summary,
    stability,
)
from dskit.data import load_dataset

pd.set_option("display.precision", 2)

# %% [markdown]
# ## Load the data

# %%
staff = load_dataset("employee_attrition")
print(f"{len(staff):,} employees, {staff.shape[1]} columns")

# %%
# Keep only the four number columns used to form segments
columns = ["Age", "MonthlyIncome", "PercentSalaryHike", "YearsAtCompany"]
hr_numbers = staff[columns]
hr_numbers.describe()

# %%
hr_numbers.hist(bins=20, figsize=(11, 6))
plt.tight_layout()
plt.show()

# %% [markdown]
# The four columns use different scales. Income runs into thousands, while salary
# hike is a few percent. Without scaling, the distance between two employees would be
# almost all about income. So you first turn each column into z-scores. A z-score says
# how many standard deviations a value sits above or below the column average. A
# standard deviation is the typical distance of a value from the average.

# %%
hr_scaled = scale_frame(hr_numbers)
hr_scaled.describe().loc[["mean", "std"]].round(3)

# %% [markdown]
# ## How many segments?
#
# The [elbow plot](../../../docs/glossary.md#patterns-time-and-text) shows, for k = 1 to 10 segments, how spread out employees are inside
# their segments. The measure is the within-cluster sum of squares (`wss`): the total
# squared distance from each employee to their segment's center. Lower means tighter
# segments. Look for the "elbow", where adding segments stops helping much.
#
# The [silhouette score](../../../docs/glossary.md#patterns-time-and-text) asks a second question. How much closer is each employee to
# their own segment than to the next-nearest one? It runs from -1 to 1. Higher is
# better.

# %%
n_restarts = settings.pick(3, 10)
elbow_table = elbow_data(hr_scaled, range(1, 11), n_init=n_restarts)

# %%
silhouettes = silhouette_by_k(hr_scaled, range(2, 11), n_init=n_restarts)

fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
elbow_plot(elbow_table, ax=axes[0])
axes[1].plot(silhouettes["k"], silhouettes["silhouette"], marker="o")
axes[1].set_xlabel("Number of clusters (k)")
axes[1].set_ylabel("Mean silhouette score")
axes[1].set_title("Silhouette score by k", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.show()

elbow_table.merge(silhouettes, on="k", how="left").set_index("k").T

# %% [markdown]
# ## k-means with four segments
#
# Four segments is a practical number for designing programs. k-means starts from
# random points, so you restart it many times. That way one unlucky start cannot decide
# the result.

# %%
kmeans_labels = kmeans_clusters(hr_scaled, 4, n_init=settings.pick(10, 1000))

print("Cluster sizes:")
print(cluster_sizes(kmeans_labels).to_string())
print(f"Total within-cluster sum of squares: {kmeans_labels.attrs['wss']:.1f}")

# %% [markdown]
# ### How well separated are the segments?
#
# For each segment, you compare two average distances:
#
# * **within**, between two members of the same segment;
# * **between**, from its members to another segment's members.
#
# If between divided by within is above 1, members sit closer to each other than to
# outsiders.

# %%
kmeans_within, kmeans_between = distance_summary(hr_scaled, kmeans_labels)
print("Average within-cluster distances:")
print(kmeans_within.round(3).to_string())
print("\nAverage between-cluster distance matrix:")
print(kmeans_between.round(3).to_string())

# %%
# Size and tightness of each segment in one table (a lower distance is tighter)
pd.DataFrame(
    {"employees": cluster_sizes(kmeans_labels), "average distance within": kmeans_within.round(3)}
).rename_axis("segment")

# %%
# The same ratio for every pair of segments. Each row uses that segment's within distance.
separation_ratios(kmeans_within, kmeans_between).round(2)

# %%
silhouette_summary(hr_scaled, kmeans_labels).T

# %% [markdown]
# ### Is the split clearer than one made on noise?
#
# k-means always returns k groups, even from data with no groups at all. And it places
# them so members sit near each other. So ratios above 1 are guaranteed. They do not
# show that the segments are real.
#
# To get a reference, run the same steps on data with no groups. Each has the same
# number of rows and columns, scaled the same way. Four kinds are used:
#
# * pure noise, bell-shaped (Gaussian) and flat (uniform);
# * shuffled columns: each column is shuffled on its own. Every column keeps its real
#   shape, including skew, but any link between columns is gone;
# * correlated Gaussian: bell-shaped noise with the same correlations as the real columns.
#
# Shuffled columns are the hardest test. Skewed columns alone can make k-means look
# good. Three scores are compared:
#
# * the lowest and highest between/within ratio;
# * the mean silhouette;
# * [stability](../../../docs/glossary.md#patterns-time-and-text): k-means is rerun on five random 90% subsets of the rows. The
#   [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text) compares each result with the full-data groups. 1 means the same groups,
#   0 means no more alike than chance.

# %%
rng = np.random.default_rng(42)
n_rows, n_columns = hr_scaled.shape
gaussian_noise = pd.DataFrame(rng.normal(size=(n_rows, n_columns)), columns=columns)
uniform_noise = pd.DataFrame(rng.uniform(size=(n_rows, n_columns)), columns=columns)
compare_sets = {
    "employees": hr_scaled,
    "Gaussian noise": scale_frame(gaussian_noise),
    "uniform noise": scale_frame(uniform_noise),
}
compare_sets["shuffled columns"] = scale_frame(
    pd.DataFrame({column: rng.permutation(hr_numbers[column].to_numpy()) for column in columns})
)
scaled_covariance = np.cov(hr_scaled.to_numpy().T)
compare_sets["correlated Gaussian"] = scale_frame(
    pd.DataFrame(
        rng.multivariate_normal(np.zeros(n_columns), scaled_covariance, size=n_rows),
        columns=columns,
    )
)

noise_rows = {}
for name, dataset in compare_sets.items():
    if name == "employees":
        labels = kmeans_labels
    else:
        labels = kmeans_clusters(dataset, 4, n_init=n_restarts)
    ratios = separation_ratios(*distance_summary(dataset, labels)).to_numpy()
    noise_rows[name] = {
        "lowest ratio": np.nanmin(ratios),
        "highest ratio": np.nanmax(ratios),
        "mean silhouette": silhouette_score(dataset, labels),
        "stability (ARI)": stability("k-means", dataset, k=4, runs=5),
    }
pd.DataFrame(noise_rows).T

# %% [markdown]
# ### Does the scaling choice matter?
#
# Monthly income and years at the company are right-skewed: a few large values. The
# skewness number below is about 0 for a balanced column and above 0 for a long right
# tail. Plain z-scores keep that skew. A common alternative takes the log first, which
# pulls in the large values. Here you log income, take log(1 + years), then z-score.
# The adjusted Rand index compares the new segments with the ones above.

# %%
print("Skewness of the raw columns:")
print(hr_numbers.skew().round(2).to_string())

logged = hr_numbers.assign(
    MonthlyIncome=np.log(hr_numbers["MonthlyIncome"]),
    YearsAtCompany=np.log1p(hr_numbers["YearsAtCompany"]),
)
scaled_logged = scale_frame(logged)
log_labels = kmeans_clusters(scaled_logged, 4, n_init=settings.pick(10, 100))
print()
print(f"Adjusted Rand index, log run vs plain run: "
      f"{adjusted_rand_score(kmeans_labels, log_labels):.3f}")  # fmt: skip
print(f"Mean silhouette of the log run: {silhouette_score(scaled_logged, log_labels):.3f}")
pd.crosstab(kmeans_labels, log_labels, rownames=["plain z-score"], colnames=["log then z-score"])

# %% [markdown]
# ### What does each segment look like?
#
# You work out averages on the original, unscaled values, so they read in years and
# dollars. The second table divides each segment's average by the overall average. A
# value of 1.00 means the same as a typical employee.

# %%
kmeans_profile = cluster_profile(hr_numbers, kmeans_labels)
kmeans_profile

# %%
profile_vs_overall(kmeans_profile).round(2)

# %%
means_only = kmeans_profile.drop(index="overall")
for column in columns:
    print(f"Highest {column}: cluster {means_only[column].idxmax()} "
          f"({means_only[column].max():,.1f})")  # fmt: skip

# %% [markdown]
# Two columns that were not used for clustering help read the segments. Performance
# rating is 3 (excellent) or 4 (outstanding). Job level runs from 1 to 5.

# %%
print(pd.crosstab(kmeans_labels, staff["PerformanceRating"], margins=True).to_string())
print()
print(pd.crosstab(kmeans_labels, staff["JobLevel"], margins=True).to_string())
print()
# Raise size against rating, for all employees
pd.crosstab(
    staff["PerformanceRating"],
    staff["PercentSalaryHike"] >= 20,
    colnames=["raise of 20% or more"],
)

# %%
rated_4 = staff["PerformanceRating"] == 4
high_raise_cluster = hr_numbers.groupby(kmeans_labels)["PercentSalaryHike"].mean().idxmax()
in_high_segment = kmeans_labels == high_raise_cluster
high_and_rated_4 = (in_high_segment & rated_4).sum()
print(f"Segment {high_raise_cluster}: {in_high_segment.sum()} members, "
      f"{high_and_rated_4} rated 4")  # fmt: skip
print(f"Share of all rating-4 staff in segment {high_raise_cluster}: "
      f"{high_and_rated_4 / rated_4.sum():.1%}")  # fmt: skip
print(f"Members of segment {high_raise_cluster} with a raise under 20%: "
      f"{(in_high_segment & (staff['PercentSalaryHike'] < 20)).sum()}")  # fmt: skip

# %%
# PCs (principal components, from PCA) are the two directions in which employees differ most.
pca_cluster_scatter(hr_scaled, kmeans_labels, title="k-means segments on two PCs")
plt.show()

# %% [markdown]
# ## Hierarchical clustering
#
# This method starts with every employee in a group of their own. It then keeps merging
# two groups at a time. Each step picks the merge that adds the least spread inside
# groups. This rule is called Ward's method. Distances are ordinary straight-line
# (Euclidean) distances between the scaled rows.
#
# The dendrogram is a tree diagram of those merges. Cutting it at one height gives four
# groups.

# %%
ward_tree = hierarchical_linkage(hr_scaled, method="ward")

dendrogram_plot(ward_tree, k=4, title="Hierarchical clustering dendrogram (Ward)")
plt.show()

# %%
ward_labels = cut_tree(ward_tree, 4, index=hr_scaled.index)

print(cluster_sizes(ward_labels).to_string())

# %%
ward_profile = cluster_profile(hr_numbers, ward_labels)
ward_profile

# %%
ward_within, ward_between = distance_summary(hr_scaled, ward_labels)
pd.DataFrame(
    {
        "k-means": [silhouette_summary(hr_scaled, kmeans_labels).loc["overall"].item(),
                    kmeans_within.mean()],
        "hierarchical": [
            silhouette_summary(hr_scaled, ward_labels).loc["overall"].item(),
            ward_within.mean()],
    },
    index=["mean silhouette", "mean within-cluster distance"],
)  # fmt: skip

# %% [markdown]
# ## Do the two methods find the same segments?

# %%
# Rows are k-means segments, columns are hierarchical segments
kmeans_vs_ward = cross_tab(kmeans_labels, ward_labels)
kmeans_vs_ward

# %%
# For each k-means segment: the hierarchical segment it overlaps most, and by how much
best_match_overlap(kmeans_vs_ward)

# %%
# The other direction: for each hierarchical segment, its best k-means match
best_match_overlap(kmeans_vs_ward.T)

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
pca_cluster_scatter(hr_scaled, kmeans_labels, ax=axes[0], title="k-means")
pca_cluster_scatter(hr_scaled, ward_labels, ax=axes[1], title="Ward")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Other methods
#
# Two more methods give a wider view. A [Gaussian mixture](../../../docs/glossary.md#patterns-time-and-text) fits oval groups that
# may overlap. [HDBSCAN](../../../docs/glossary.md#patterns-time-and-text) looks for dense areas and leaves rows outside them with no group.
# Stability is the same subset test as above.

# %%
_, methods_table = compare_methods(hr_scaled, k=4)
methods_table

# %% [markdown]
# HDBSCAN's answer depends on its settings. `min_cluster_size` is the smallest crowd
# that counts as a group (here 2% of the rows). `min_samples` is how many close
# neighbors a point needs to sit in a crowd, and defaults to `min_cluster_size`.

# %%
default_size = max(10, round(0.02 * len(hr_scaled)))
density_rows = []
for min_samples in [None, 5, 1]:
    density = HDBSCAN(min_cluster_size=default_size, min_samples=min_samples, copy=True)
    found = density.fit_predict(hr_scaled.to_numpy())
    density_rows.append({
        "min_samples": "default (same as size)" if min_samples is None else min_samples,
        "groups found": len(set(found) - {-1}),
        "share left without a group": (found == -1).mean(),
    })  # fmt: skip
pd.DataFrame(density_rows)

# %% [markdown]
# ## Findings
#
# These numbers come from the full-data run (the executed notebook in this folder).
#
# * **k-means with k = 4 gives four readable segments.** It splits the 1,470 employees
#   like this:
#   * 717 *early-career staff on standard raises*: average age 32.7, $4,544 a month,
#     13.0% raise, 5.6 years. None of them has a rating of 4.
#   * 371 *early-career staff on high raises*: similar age and pay, but a 20.0% raise.
#     189 of them are rated 4 (outstanding), which is 83.6% of all rating-4 staff.
#     The other 182 got a raise under 20%. Most of the 371 sit at job level 1 (172)
#     or 2 (156).
#   * 247 *senior mid-tenure hires*: age 49.6, $10,376, only 5.5 years at the company.
#   * 135 *long-tenure leaders*: 21.6 years, $14,639 a month.
# * **The high-raise segment is largely a rating split.** In this data, a raise of 20%
#   or more goes with a rating of 4 for all 226 rating-4 employees. So that segment
#   mostly restates the performance rating, and a program owner can use the rating
#   directly.
# * **The between/within ratios prove nothing on their own.** They run from 1.32 to
#   2.75: outsiders sit that many times farther away than fellow members. Shuffled
#   columns, which keep each column's shape but lose every link between columns, still
#   give 1.37 to 1.92, and correlated Gaussian noise gives 1.33 to 2.05.
# * **The real segments are barely tighter than ones cut from shuffled data.** The mean
#   silhouette is 0.31, against 0.28 for shuffled columns and 0.17 for Gaussian noise.
#   Treat the segments as a convenient split, not a discovery.
# * **k = 4 is a choice made for program design.** k = 2 scores higher (silhouette
#   0.39, against 0.31 at k = 4), and the elbow is gradual.
# * **HDBSCAN finds no dense groups at its default settings.** It leaves 100.0% of
#   employees without a group. With `min_samples` = 1 it finds 3 groups and leaves about
#   10% out, so that answer depends on the setting.
# * **Repeatability does not show real structure.** On random 90% subsets, k-means gives
#   almost the same segments (adjusted Rand index 0.99). Shuffled columns score 0.98
#   and correlated noise 0.95, so stable slices can come from column shapes alone.
# * **Membership depends on scaling.** Logging income and years before z-scoring gives
#   segments that agree with the plain run only at an adjusted Rand index of 0.462. That
#   is about halfway between chance (0) and the same groups (1), and the silhouette is
#   lower too (0.232 against 0.31). Pick the scaling before naming segments.
# * **Ward clustering matches two segments well.** The standard-raise and high-raise
#   groups match both ways: 80.1% and 98.4% one way, 95.5% and 83.9% back.
# * **Ward matches the other two segments loosely.** 83.7% of long-tenure leaders land
#   in one Ward cluster, but leaders make up only 58.5% of it. The senior mid-tenure
#   hires match least (53.8% one way, 55.2% back). Treat those two segments as
#   provisional.
# * **Ward segments are as tight as the k-means ones but overlap more.** Mean
#   within-cluster distance is about the same (1.91 for Ward, 1.92 for k-means). The
#   mean silhouette is lower (0.24 against 0.31).
# * **k-means is the steadiest base for programs.** Its stability is 0.99, against 0.55
#   for Ward and 0.95 for a Gaussian mixture (silhouette 0.23). Ward's groups reshuffle
#   when a few rows change.
# * **This data cannot rank segments by retention risk.** The copy used here has no
#   column saying who left. To target retention, add leaving data and compare the
#   leaving rate per segment before spending budget.
#
# ## Reuse
#
# * Template: `templates/05-clustering/segmentation.py`
# * Functions: `dskit.cluster.segmentation.scale_frame`, `elbow_data` / `elbow_plot`,
#   `kmeans_clusters`, `cluster_profile`, `distance_summary`, `silhouette_by_k`,
#   `silhouette_summary`, `hierarchical_linkage`, `cut_tree`, `dendrogram_plot`,
#   `cross_tab`, `best_match_overlap`, `pca_cluster_scatter`.
