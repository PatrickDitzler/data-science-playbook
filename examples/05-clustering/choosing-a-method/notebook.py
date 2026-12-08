# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # Four ways to find groups, and how to pick one
#
# You have a table of staff or customers and want to know if it splits into natural
# groups. Which grouping method should you trust? Pick the wrong one and you can act on
# groups that are not really there.
#
# [Clustering](../../../docs/glossary.md#patterns-time-and-text) means asking the computer to sort rows into groups of similar cases,
# without telling it what the groups are. There are many ways to do it. Each one has its
# own idea of what a group looks like. So they can give very different answers on the
# same data.
#
# This notebook tries four common methods:
#
# * **k-means:** picks k center points and puts each row with its nearest center. It
#   expects round groups of similar size.
# * **hierarchical (Ward):** starts with every row alone and keeps joining the two
#   closest groups until k are left.
# * **[Gaussian mixture](../../../docs/glossary.md#patterns-time-and-text):** fits k
#   oval-shaped clouds that may overlap and differ in size.
#   Gaussian means each cloud is bell-shaped: dense in the middle, thinning out.
# * **density ([HDBSCAN](../../../docs/glossary.md#patterns-time-and-text)):** looks for crowded areas of any shape. It decides the number of
#   groups itself, and leaves rows in empty areas without a group.
#
# You first see them on two small made-up datasets where you know the right answer.
# Then you run them on real employee data, where you do not.
#
# For each method you get three checks:
#
# * a **picture** of the groups;
# * the **[silhouette score](../../../docs/glossary.md#patterns-time-and-text)**, from -1 to 1: how much closer each row is to its own group
#   than to the next group. Higher means tighter, better separated groups;
# * **[stability](../../../docs/glossary.md#patterns-time-and-text)**: run the method five more times, each time on a different random 90% of
#   the rows. Then measure how well the groups agree with the first run. The score is
#   the [adjusted Rand index](../../../docs/glossary.md#patterns-time-and-text): 1 means the same groups, 0 means no better than chance. Groups
#   that change every time you run the method are not worth acting on.
#
# **Data:** two made-up datasets from scikit-learn, then the IBM HR Analytics Employee
# Attrition sample (1,470 fictional employees created by IBM; not shared here).
# [FAST mode](../../../docs/glossary.md#data-and-set-up) uses [stand-in data](../../../docs/glossary.md#data-and-set-up) for the employees.

# %%
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.datasets import make_blobs, make_moons
from sklearn.metrics import adjusted_rand_score

from dskit import settings
from dskit.cluster import segmentation
from dskit.data import load_dataset

pd.set_option("display.precision", 3)
RUNS = settings.pick(3, 5)

# %% [markdown]
# ## Two datasets where you know the answer
#
# * **Blobs:** three round clouds of different sizes and spreads.
# * **Moons:** two curved shapes that hook into each other.
#
# Because you made them, you know the true group of every point. So you can also score
# each method against the truth ("match truth", adjusted Rand index). Real data never
# gives you this column.

# %%
blobs, blobs_truth = make_blobs(
    n_samples=600,
    centers=[[0, 0], [5, 0], [2.5, 4]],
    cluster_std=[0.6, 1.2, 0.4],
    random_state=settings.SEED,
)
moons, moons_truth = make_moons(n_samples=600, noise=0.07, random_state=settings.SEED)
shapes = {"blobs": (blobs, blobs_truth, 3), "moons": (moons, moons_truth, 2)}

results = {}
for name, (points, truth, k) in shapes.items():
    labels, table = segmentation.compare_methods(points, k=k, runs=RUNS, seed=settings.SEED)

    # Score only the points each method put in a group (the density method leaves some out)
    match_truth = []
    for method in labels:
        grouped = labels[method].to_numpy() > 0
        match_truth.append(round(adjusted_rand_score(truth[grouped], labels[method][grouped]), 3))
    table["match truth"] = match_truth
    results[name] = (labels, table)

# %%
fig, axes = plt.subplots(2, 4, figsize=(16, 7.5))
for row, (name, (points, _, _)) in enumerate(shapes.items()):
    labels = results[name][0]
    for column, method in enumerate(segmentation.METHODS):
        segmentation.plot_groups(
            points, labels[method], ax=axes[row, column], title=f"{name}: {method}"
        )
plt.tight_layout()
plt.show()

# %% [markdown]
# Each panel shows the same points, colored by the group a method chose. Gray crosses
# are points the density method left without a group.

# %%
results["blobs"][1]

# %%
results["moons"][1]

# %% [markdown]
# **What the made-up shapes show**
#
# * **Round blobs:** all four methods find the right groups (match truth 0.94 to 0.995,
#   where 1 is a perfect match). The Gaussian mixture does best (0.995), because it can
#   fit blobs of different spread.
# * **Curved moons:** only the density method finds the true shapes (match truth 1.000).
#   k-means cuts each moon in half (0.242, close to a chance match).
# * **The scores can mislead.** On the moons, k-means has the highest silhouette (0.489)
#   and perfect stability (1.000). Yet its groups are wrong. Both scores favor round
#   groups. So always look at the picture as well as the numbers.
# * Hierarchical clustering is the least stable on the moons (0.682). Small changes in
#   the data move its groups.

# %% [markdown]
# ## Real data: employees
#
# Now the same four methods on four columns HR holds for everyone: age, monthly income,
# last salary increase, and years at the company. These are the columns used in the
# workforce-segments example.
#
# The columns are on very different scales: income is in thousands, the raise is a few
# percent. Distance-based methods would then group almost only by income. So each
# column is first turned into a z-score. A z-score says how many standard deviations a
# value is above or below the column average. A standard deviation is the typical
# distance of a value from the average.

# %%
employees = load_dataset("employee_attrition")
columns = ["Age", "MonthlyIncome", "PercentSalaryHike", "YearsAtCompany"]
scaled = segmentation.scale_frame(employees, columns)
print(f"{len(scaled):,} employees, {len(columns)} columns")

# %%
by_k = []
for k in (3, 4, 5):
    labels_at_k, table_at_k = segmentation.compare_methods(
        scaled, k=k, runs=RUNS, seed=settings.SEED
    )
    by_k.append(table_at_k.assign(k=k).set_index("k", append=True))
    if k == 4:
        employee_labels = labels_at_k
comparison = pd.concat(by_k).reorder_levels(["k", "method"]).sort_index()
comparison

# %% [markdown]
# The density method ignores k, so its rows repeat. Below are the groups each method
# finds with k = 4. They are drawn with [PCA](../../../docs/glossary.md#patterns-time-and-text) (principal component analysis). PCA squeezes
# the four columns into the two directions where employees differ most, so they fit on
# a flat chart.

# %%
fig, axes = plt.subplots(1, 4, figsize=(16, 4))
for ax, method in zip(axes, segmentation.METHODS, strict=True):
    segmentation.plot_groups(scaled, employee_labels[method], ax=ax, title=method)
plt.tight_layout()
plt.show()

# %% [markdown]
# Do the methods agree with each other? This table counts employees by their k-means
# group (rows) and their Gaussian mixture group (columns). One large number in each row
# means the two methods found the same group.

# %%
segmentation.cross_tab(employee_labels["k-means"], employee_labels["gaussian mixture"],
              names=("k-means", "gaussian mixture"))  # fmt: skip

# %%
agreement = adjusted_rand_score(employee_labels["k-means"], employee_labels["gaussian mixture"])
print(f"overall agreement, k-means vs Gaussian mixture (adjusted Rand index): {agreement:.3f}")

# %% [markdown]
# The density method found no group at its default settings. Its answer depends on two
# settings. `min_cluster_size` is the smallest crowd that counts as a group. Here the
# default is 2% of the rows. `min_samples` is how many close neighbors a point needs to
# sit in a crowd. It defaults to `min_cluster_size`. Try a few values.

# %%
default_size = max(10, round(0.02 * len(scaled)))
density_rows = []
for min_samples in [None, 5, 1]:
    density = HDBSCAN(min_cluster_size=default_size, min_samples=min_samples, copy=True)
    found = density.fit_predict(scaled.to_numpy())
    density_rows.append({
        "min_cluster_size": default_size,
        "min_samples": "default (same as size)" if min_samples is None else min_samples,
        "groups found": len(set(found) - {-1}),
        "share left without a group": (found == -1).mean(),
    })  # fmt: skip
pd.DataFrame(density_rows)

# %% [markdown]
# Here are the k-means groups described in the original units, so a person can judge
# whether they make sense.

# %%
segmentation.cluster_profile(employees[columns], employee_labels["k-means"])

# %% [markdown]
# ## Findings
#
# * **The density method finds no dense groups at its default settings.** It puts
#   every employee in "no group". With `min_samples` = 5 it finds 2 small groups and
#   leaves 91.5% out, and with `min_samples` = 1 it finds 3 groups and leaves 10.1% out.
#   So the answer depends on the setting, and the groups below are best read as slices
#   of one cloud, not as separate kinds of people.
# * **k-means gives the steadiest slices.** It has the highest silhouette at every k
#   (0.306 at k = 4, against 0.232 for the Gaussian mixture and 0.241 for
#   hierarchical). Its stability is the best too, 0.991 at k = 4, so reruns give almost
#   the same groups. A silhouette near 0.3 still means the groups overlap a lot.
# * **Hierarchical clustering is not reliable here.** Its stability is only 0.547 to
#   0.628, against 0.818 to 0.991 for k-means. Leave out 10% of employees and its
#   groups reshuffle.
# * **Five groups is too many.** At k = 5, k-means stability falls to 0.818 (0.991 at
#   k = 4) and the Gaussian mixture to 0.625 (0.949 at k = 4). Reruns no longer agree
#   on who belongs where.
# * **Two methods partly agree.** At k = 4, 572 of the 717 employees in k-means group 1
#   land in one Gaussian mixture group, and 294 of the 371 in group 3 do too. Overall
#   agreement is moderate: an adjusted Rand index of 0.567, where 1 means the same
#   groups and 0 means chance.
# * **The four k-means groups differ by age, pay, raise, and years of service:**
#   1. 717 younger staff (average age 33) on lower pay with small raises (13%);
#   2. 135 long-serving senior staff (about 22 years at the company, highest pay);
#   3. 371 staff like group 1 in age and pay, but with big raises (20%);
#   4. 247 older, well-paid staff (average age 50) who joined recently (about 5.5 years).
#
# **What this means for a decision:** an HR team can use these four k-means groups to
# describe its staff in four short profiles. Stability alone does not show they are
# real groups: the workforce-segments example gets almost the same stability with
# every column shuffled.
# This data has no leaving column, so it cannot say which group is at risk of leaving.
# People near a border could belong to either group.

# %% [markdown]
# ## Which one should I use?
#
# | What your data looks like | Try first | Watch out for |
# |---|---|---|
# | Round groups of about the same size, numbers only | k-means | It always returns k groups, even when there are none. Check stability. |
# | You want to see how groups split into smaller ones | hierarchical (Ward) | It is slow above about 10,000 rows. It can change a lot when a few rows change. |
# | Groups of different sizes or oval shapes that overlap | Gaussian mixture | It needs more rows per group. Results depend on the random start. |
# | Curved or odd shapes, or many rows that fit no group | density (HDBSCAN) | It may find no groups at all. `min_cluster_size` and `min_samples` change the answer, so try a few. |
# | You do not know | k-means and one other | Use groups that both methods find and that stay stable. Stability alone does not prove real groups. |
#
# Two rules hold for every method. First, put columns on the same scale. Second, the
# number of groups is a choice you make, not a fact about the data. The silhouette score
# and stability help you choose, but they are guides, not answers.
#
# **Reuse:** `dskit.cluster.segmentation`: `compare_methods`, `cluster_with`,
# `stability`, `plot_groups`, `scale_frame`, `cluster_profile`, `cross_tab`.
# Template: `templates/05-clustering/compare_clustering.py`.
