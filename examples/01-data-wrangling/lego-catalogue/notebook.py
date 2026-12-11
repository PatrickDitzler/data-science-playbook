# ---
# jupyter:
#   kernelspec:
#     display_name: Python 3
#     language: python
#     name: python3
# ---

# %% [markdown]
# # How has the LEGO catalog changed?
#
# **This notebook asks whether LEGO sets are getting bigger, and what they are made
# of.** The answer is spread across many linked tables, as in most company databases.
# So this is also practice in joining tables without losing or doubling rows.
#
# Rebrickable is a fan-run database of every LEGO set. It lists the parts and colors
# in each set and the minifigures that come with it. The data is spread over twelve
# linked tables.
#
# A join matches rows from two tables on a shared column, like matching a receipt to
# the products it lists. This notebook joins the tables to answer four questions:
#
# * Have sets grown bigger over the decades?
# * Which product lines are largest?
# * Which colors does LEGO use most?
# * How often does the same minifigure appear in more than one set?
#
# Along the way you use a few lookup functions: themes by year, sets by theme,
# minifigures by set and the reverse, and a full parts list. Each one filters first
# and joins second, so a query only touches the rows it needs.
#
# **Data:** Rebrickable database downloads (free to use; LEGO is a trademark of the
# LEGO Group, which does not sponsor or endorse this analysis). FAST mode uses a saved
# 500-set subset. All twelve tables in it still link up correctly.

# %%
import matplotlib.pyplot as plt
import pandas as pd

from dskit import settings
from dskit.data import load_dataset
from dskit.wrangle.merging import (
    key_coverage,
    largest_set_named,
    minifigs_in_set,
    minifigs_in_theme,
    parts_list,
    sets_in_theme,
    sets_with_minifig,
    theme_of_set,
    theme_roots,
    themes_in_year,
)

pd.set_option("display.max_columns", None)

# %% [markdown]
# ## The schema
#
# The schema is the map of how the tables link. Sets link to everything else through
# **inventories**. An inventory is a set's contents list. A set can have several
# inventory versions, for example a re-release with changed parts. Each inventory lists
# its parts (with color and quantity), its minifigures, and any smaller sets inside it.
#
# A key is the column used to match rows between tables.
#
# | Table | Key | Links to |
# |---|---|---|
# | `themes` | `id` | `parent_id` -> `themes.id` (sub-themes) |
# | `sets` | `set_num` | `theme_id` -> `themes.id` |
# | `inventories` | `id` | `set_num` -> `sets.set_num` (or a minifigure's `fig_num`) |
# | `inventory_parts` | (`inventory_id`, `part_num`, `color_id`) | `inventories.id`, `parts.part_num`, `colors.id` |
# | `inventory_minifigs` | (`inventory_id`, `fig_num`) | `inventories.id`, `minifigs.fig_num` |
# | `inventory_sets` | (`inventory_id`, `set_num`) | `inventories.id`, `sets.set_num` |
# | `minifigs` | `fig_num` | |
# | `parts` | `part_num` | `part_cat_id` -> `part_categories.id` |
# | `part_categories` | `id` | |
# | `part_relationships` | (`child_part_num`, `parent_part_num`) | `parts.part_num` (prints, molds, alternates) |
# | `elements` | `element_id` | `part_num` -> `parts.part_num`, `color_id` -> `colors.id` |
# | `colors` | `id` | |

# %%
lego = load_dataset("lego")
if settings.FAST:
    print("FAST mode: 500-set sample, so counts below are a small fraction of the catalog")

inventories = lego["inventories"]
inventory_sets = lego["inventory_sets"]
sets = lego["sets"]
themes = lego["themes"]
inventory_minifigs = lego["inventory_minifigs"]
minifigs = lego["minifigs"]
inventory_parts = lego["inventory_parts"]
part_categories = lego["part_categories"]
parts = lego["parts"]
colors = lego["colors"]
part_relationships = lego["part_relationships"]
elements = lego["elements"]

pd.DataFrame(
    {
        name: {"rows": len(table), "columns": ", ".join(table.columns)}
        for name, table in lego.items()
    }
).T

# %% [markdown]
# Before you trust a join, check that its keys line up. First, check what share of rows
# find a match. A match rate of 1 means every row finds a partner.
#
# Then check that the key in the second table is unique. If it is not, the join copies
# rows and your counts grow by mistake. `left_missing_keys` counts the rows of the first
# table that have no key at all.

# %%
pd.DataFrame(
    {
        "sets -> themes": key_coverage(sets, themes, "theme_id", "id"),
        "inventories -> sets": key_coverage(inventories, sets, "set_num"),
        "inventory_parts -> inventories": key_coverage(
            inventory_parts, inventories, "inventory_id", "id"
        ),
        "inventory_parts -> colors": key_coverage(inventory_parts, colors, "color_id", "id"),
        "inventory_minifigs -> minifigs": key_coverage(inventory_minifigs, minifigs, "fig_num"),
    }
).T

# %% [markdown]
# Some inventories match no set. These belong to minifigures, whose `set_num` is a
# `fig-` number. So you should expect that match rate to be below 1.
#
# ## A first look at the sets


# %%
avg_parts = round(sets["num_parts"].mean())
median_parts = round(sets["num_parts"].median())
max_parts = sets["num_parts"].max()

print(f"sets: {len(sets):,}, released {sets['year'].min()} to {sets['year'].max()}")
print(f"parts per set: mean {avg_parts}, median {median_parts}, max {max_parts:,}")
no_parts = (sets["num_parts"] == 0).sum()
print(f"sets with no parts listed (books, gear, packs of other sets): {no_parts:,}")

# %%
sets[sets["num_parts"] == sets["num_parts"].max()][["set_num", "name", "year", "num_parts"]]

# %% [markdown]
# ## Lookups across the tables
#
# You pass the dict of tables into the functions in `dskit.wrangle.merging`. The
# example used throughout is the largest edition of the Millennium Falcon. In FAST
# mode it is the largest set in the sample that comes with minifigures.

# %%
if (sets["name"] == "Millennium Falcon").any():
    showcase_name = "Millennium Falcon"
else:
    with_figs = inventories.loc[
        inventories["id"].isin(inventory_minifigs["inventory_id"]), "set_num"
    ]
    showcase_name = sets[sets["set_num"].isin(with_figs)].nlargest(1, "num_parts")["name"].iloc[0]

showcase_set = largest_set_named(lego, showcase_name)
showcase = sets[sets["set_num"] == showcase_set].iloc[0]
showcase_version = inventories.loc[inventories["set_num"] == showcase_set, "version"].min()
showcase_theme = theme_of_set(lego, showcase_set)
print(
    f"{showcase_set}: {showcase['name']} ({showcase['year']}), "
    f"{showcase['num_parts']:,} parts, theme {showcase_theme}"
)

# %% [markdown]
# Here are its minifigures, from the first inventory version.

# %%
showcase_figs = minifigs_in_set(lego, showcase_set, showcase_version)
showcase_figs

# %% [markdown]
# Next, every theme that released a set in the same year, and every set in the same
# theme. One theme name can have more than one theme id, so the name lookup collects
# all of them.

# %%
same_year = themes_in_year(lego, int(showcase["year"]))
same_theme = sets_in_theme(lego, showcase_theme)
print(f"themes active in {showcase['year']}: {len(same_year)}")
print(f"sets in any theme named {showcase_theme!r}: {len(same_theme):,}")
same_theme.sort_values("num_parts", ascending=False).head()

# %% [markdown]
# Then all minifigures that ever appeared in this set's theme. After that, for each
# minifigure in this set, the number of sets it appears in.

# %%
theme_figs = minifigs_in_theme(lego, showcase["theme_id"])
print(f"distinct minifigures in theme id {showcase['theme_id']}: {len(theme_figs):,}")

fig_reach = pd.DataFrame(
    [
        {
            "fig_num": fig_num,
            "minifig_name": name,
            "sets": sets_with_minifig(lego, fig_num)["set_num"].nunique(),
        }
        for fig_num, name in zip(
            showcase_figs["fig_num"], showcase_figs["minifig_name"], strict=True
        )
    ]
).sort_values("sets", ascending=False)
fig_reach

# %% [markdown]
# Finally, the full parts list. It joins four tables: inventories, inventory parts,
# parts, and colors.

# %%
showcase_parts = parts_list(lego, showcase_set, showcase_version)
spare_lines = showcase_parts["is_spare"].astype(str).str.lower().isin(["true", "t"])
print(
    f"{len(showcase_parts):,} part/color lines, {showcase_parts['quantity'].sum():,} pieces, "
    f"{showcase_parts.loc[spare_lines, 'quantity'].sum():,} of them spares"
)
showcase_parts.groupby("color")["quantity"].sum().sort_values(ascending=False).head(8)

# %% [markdown]
# ## The catalog as a whole
#
# The rest of the notebook summarizes every set. Sets with no parts listed (books,
# gear, bundles) are left out of the size figures. So are years after the last full
# year in the download, because a part-year would look too small.
#
# Set sizes are skewed: a few huge sets sit far above the rest. So the median (the
# middle set when sorted by size) describes a typical set better than the mean. The
# 90th percentile is the size that only the largest 10% of sets exceed.

# %%
LAST_YEAR = 2025
built = sets[(sets["num_parts"] > 0) & (sets["year"] <= LAST_YEAR)]

by_year = built.groupby("year").agg(
    sets_released=("set_num", "count"),
    median_parts=("num_parts", "median"),
    p90_parts=("num_parts", lambda parts: parts.quantile(0.9)),
)
by_decade = (
    built.assign(decade=built["year"] // 10 * 10)
    .groupby("decade")
    .agg(
        sets_released=("set_num", "count"),
        years=("year", "nunique"),
        median_parts=("num_parts", "median"),
        mean_parts=("num_parts", "mean"),
    )
)
by_decade["sets_per_year"] = by_decade["sets_released"] / by_decade["years"]
by_decade["median_vs_previous"] = by_decade["median_parts"] / by_decade["median_parts"].shift()
by_decade.round({"mean_parts": 0, "sets_per_year": 0, "median_vs_previous": 2})

# %%
fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
axes[0].bar(by_year.index, by_year["sets_released"], color="tab:blue")
axes[0].set_title("Sets released per year")
axes[0].set_xlabel("Year")
axes[0].set_ylabel("Sets")
axes[1].plot(by_year.index, by_year["median_parts"], label="median", color="tab:blue")
axes[1].plot(by_year.index, by_year["p90_parts"], label="90th percentile", color="tab:orange")
axes[1].set_title("Parts per set")
axes[1].set_xlabel("Year")
axes[1].set_ylabel("Parts")
axes[1].legend()
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Biggest product lines
#
# Themes form a tree. For example, a "Police" sub-theme sits under "City". Count every
# set under its top-level theme to get one bar per product line.

# %%
roots = theme_roots(themes)
theme_names = themes.set_index("id")["name"]
built_roots = built.assign(root_theme=built["theme_id"].map(roots).map(theme_names))

theme_sizes = (
    built_roots.groupby("root_theme")
    .agg(sets=("set_num", "count"), total_parts=("num_parts", "sum"),
         first_year=("year", "min"), last_year=("year", "max"))
    .sort_values("sets", ascending=False)
)  # fmt: skip
print(f"top-level themes: {len(theme_sizes)}")
theme_sizes.head(15)

# %%
top_themes = theme_sizes.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top_themes.index, top_themes["sets"], color="tab:blue")
ax.set_title("Top-level themes with the most sets")
ax.set_xlabel("Sets (with at least one part)")
plt.tight_layout()
plt.show()

# %% [markdown]
# ### Most-used colors
#
# Count pieces from the first inventory version of every set, leaving out spare parts.
# As in the lookups above, filter the inventories before the join to keep it small.

# %%
set_inventories = inventories[
    (inventories["version"] == 1) & inventories["set_num"].isin(built["set_num"])
][["id", "set_num"]]
spare = inventory_parts["is_spare"].astype(str).str.lower().isin(["true", "t"])
pieces = inventory_parts[~spare].merge(
    set_inventories, left_on="inventory_id", right_on="id", how="inner"
)
color_use = (
    pieces.groupby("color_id")["quantity"]
    .sum()
    .rename("pieces")
    .reset_index()
    .merge(colors[["id", "name", "rgb"]], left_on="color_id", right_on="id", how="inner")
    .sort_values("pieces", ascending=False)
)
color_use["share_%"] = color_use["pieces"] / color_use["pieces"].sum() * 100
print(f"colors used: {len(color_use)}; pieces counted: {color_use['pieces'].sum():,}")
color_use[["name", "rgb", "pieces", "share_%"]].head(10).round(2)

# %%
top_colors = color_use.head(15).iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 6))
ax.barh(top_colors["name"], top_colors["share_%"], color="#" + top_colors["rgb"],
        edgecolor="black")  # fmt: skip
ax.set_title("Share of all pieces by color (bars drawn in the color itself)")
ax.set_xlabel("% of pieces")
plt.tight_layout()
plt.show()

# %% [markdown]
# Here is how the top colors' shares (% of pieces) changed by decade.

# %%
pieces_years = pieces.merge(built[["set_num", "year"]], on="set_num", how="inner")
pieces_years["decade"] = pieces_years["year"] // 10 * 10
decade_colors = pieces_years.pivot_table(
    index="decade", columns="color_id", values="quantity", aggfunc="sum", fill_value=0
)
decade_share = decade_colors.div(decade_colors.sum(axis=1), axis=0) * 100
top_ids = color_use["color_id"].head(6)
decade_share[top_ids].rename(columns=colors.set_index("id")["name"]).round(1)

# %% [markdown]
# ### Minifigures shared between sets
#
# For every minifigure, count the different sets it comes in.

# %%
fig_sets = (
    inventory_minifigs.merge(inventories, left_on="inventory_id", right_on="id", how="inner")
    .merge(sets[["set_num"]], on="set_num", how="inner")
    .groupby("fig_num")["set_num"]
    .nunique()
    .rename("sets")
)
share_counts = fig_sets.value_counts().sort_index()
print(f"minifigures in at least one set: {len(fig_sets):,}")
print(
    f"in exactly one set: {(fig_sets == 1).mean():.1%}; "
    f"in five or more: {(fig_sets >= 5).mean():.1%}"
)
most_shared = fig_sets.nlargest(12).to_frame().join(minifigs.set_index("fig_num")["name"])
most_shared

# %%
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
capped = fig_sets.clip(upper=10)
figs_per_count = capped.value_counts().sort_index()
bar_labels = figs_per_count.index.astype(str).str.replace("10", "10+")
axes[0].bar(bar_labels, figs_per_count.to_numpy(), color="tab:blue")
axes[0].set_title("Minifigures by number of sets they appear in")
axes[0].set_xlabel("Sets")
axes[0].set_ylabel("Minifigures")
short_names = most_shared["name"].str.slice(0, 40).iloc[::-1]
axes[1].barh(short_names, most_shared["sets"].iloc[::-1], color="tab:orange")
axes[1].set_title("Most widely shared minifigures")
axes[1].set_xlabel("Sets")
plt.tight_layout()
plt.show()

# %% [markdown]
# ## Findings
#
# These numbers come from the run on the full data (the executed notebook in this
# folder).
#
# * **Sets have grown since the 1980s.** Among sets with parts, the median rose from 32
#   parts in the 1980s to 41 in the 1990s, 50 in the 2000s, 62 in the 2010s, and **113
#   in the 2020s**. So the median 2020s set has 1.8 times the parts of a 2010s one.
#   Before that, the median fell from 56 parts in the 1970s to 32 in the 1980s.
# * **A few very large sets pull the mean far above the median.** The mean rose from 126
#   parts in the 1990s to 370 in the 2020s. So the median is the better guide to a
#   typical set.
# * **The 2020s release the most sets per year.** The 2010s released the most sets in
#   total (6,260), but the 2020s cover only six years. Per year, the 2020s release
#   more: 802 sets against 626.
# * **Duplo has the most sets.** It has 1,376, then Educational and Dacta (971), Star
#   Wars (958), and City (845). By total parts, Star Wars comes first (398,282) and
#   Technic second among the top 15 lines.
# * **Black is the most-used color.** It makes up 18.2% of 4,169,903 pieces, spares left
#   out, followed by Light Bluish Gray (11.4%) and White (11.2%).
# * **Red has faded.** It fell from 27% of pieces in the 1960s to 5% in the 2020s. The
#   bluish grays only appear from the 2000s, when they replaced the older grays.
# * **Most minifigures come in only one set.** Of 17,090 minifigures that appear in a
#   set, 80.6% appear in exactly one, and only 2.3% in five or more. So a collector who
#   wants a given figure usually has to buy one specific set. The most shared is a
#   standard skeleton (41 sets), then a battle droid (37), and the classic red spaceman
#   (35).
# * **The 2017 Millennium Falcon has 7,541 parts by the catalog's own count.** Its
#   four-table parts list has 726 part/color lines and 7,649 pieces, 150 of them spares,
#   so the two counts differ. Two thirds of the pieces are in the two bluish grays. Its
#   Chewbacca minifigure appears in 21 sets, but the Porg appears in only this one.
#
# ## Reuse
#
# * Template: `templates/01-data-wrangling/multi_table_join.py`. It runs a chain of
#   joins with `chain_merge` and logs the rows and key matches after each step. You set
#   it up with table names and join keys.
# * Functions: `dskit.wrangle.merging` lookups (`themes_in_year`, `sets_in_theme`,
#   `theme_of_set`, `largest_set_named`, `minifigs_in_set`, `minifigs_in_theme`,
#   `sets_with_minifig`, `parts_list`), plus `theme_roots` and `key_coverage`.
