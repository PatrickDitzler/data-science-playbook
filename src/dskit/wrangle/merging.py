"""Join related tables.

Three groups of helpers:

* **Catalog lookups** on the LEGO catalog tables: sets, themes, inventories,
  minifigures, parts, and colors. Each lookup filters a table *before* it joins,
  so it only touches the rows it needs. You pass in the dict of tables.
* **General join tools**: a check to run on a key before you join, and a chain of
  joins that logs each step.
* **Workbook tools**: tidy the sheet and column names of an Excel file, and split a
  letter code into one 0/1 column per letter.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import pandas as pd

# Catalog lookups
#
# Each one takes ``lego``, the dict of tables from ``load_dataset("lego")``. Only the
# tables a lookup uses need to be in it.


def _names(table: pd.DataFrame, key: str, key_as: str, name_as: str) -> pd.DataFrame:
    """Return the key and ``name`` columns of a table, renamed."""
    return table[[key, "name"]].rename(columns={key: key_as, "name": name_as})


def _inventory_ids(lego: Mapping[str, pd.DataFrame], set_num: str, version: int) -> pd.Series:
    """Return the inventory ids of one version of a set."""
    inventories = lego["inventories"]
    match = (inventories["set_num"] == set_num) & (inventories["version"] == version)
    return inventories.loc[match, "id"]


def themes_in_year(lego: Mapping[str, pd.DataFrame], year: int) -> pd.DataFrame:
    """Return the themes that released at least one set in ``year``, with how many.

    Columns: ``theme_id``, ``theme_name``, ``sets``. Busiest theme first.
    """
    sets = lego["sets"]
    released = sets.loc[sets["year"] == year].groupby("theme_id").size().rename("sets")
    result = released.reset_index().merge(
        _names(lego["themes"], "id", "theme_id", "theme_name"), on="theme_id", how="inner"
    )
    result = result[["theme_id", "theme_name", "sets"]]
    return result.sort_values(["sets", "theme_name"], ascending=[False, True], ignore_index=True)


def sets_in_theme(lego: Mapping[str, pd.DataFrame], theme_name: str) -> pd.DataFrame:
    """Return every set in any theme called ``theme_name``.

    One name can belong to several theme ids, for example a sub-theme that shares its
    parent's name. Columns: ``set_num``, ``set_name``, ``year``, ``num_parts``,
    ``theme_id``. Newest first.
    """
    themes, sets = lego["themes"], lego["sets"]
    theme_ids = themes.loc[themes["name"] == theme_name, "id"]
    result = sets.loc[sets["theme_id"].isin(theme_ids)]
    result = result[["set_num", "name", "year", "num_parts", "theme_id"]].rename(
        columns={"name": "set_name"}
    )
    return result.sort_values(["year", "set_num"], ascending=[False, True], ignore_index=True)


def theme_of_set(lego: Mapping[str, pd.DataFrame], set_num: str) -> str | None:
    """Return the theme name of one set, or ``None`` if the set (or its theme) is unknown."""
    sets, themes = lego["sets"], lego["themes"]
    theme_ids = sets.loc[sets["set_num"] == set_num, "theme_id"]
    names = themes.loc[themes["id"].isin(theme_ids), "name"]
    return None if names.empty else str(names.iloc[0])


def largest_set_named(lego: Mapping[str, pd.DataFrame], set_name: str) -> str:
    """Return the set number of the set called ``set_name`` that has the most parts."""
    sets = lego["sets"]
    named = sets[sets["name"] == set_name]
    if named.empty:
        raise KeyError(
            f"no set called {set_name!r} in the sets table. Check the exact name, including case."
        )
    return str(named.loc[named["num_parts"].idxmax(), "set_num"])


def minifigs_in_set(
    lego: Mapping[str, pd.DataFrame], set_num: str, version: int = 1
) -> pd.DataFrame:
    """Return the minifigures in one inventory version of a set.

    Columns: ``fig_num``, ``minifig_name``, ``minifig_parts``, ``quantity``. By name.
    """
    links = lego["inventory_minifigs"]
    links = links.loc[links["inventory_id"].isin(_inventory_ids(lego, set_num, version))]
    minifigs = lego["minifigs"][["fig_num", "name", "num_parts"]].rename(
        columns={"name": "minifig_name", "num_parts": "minifig_parts"}
    )
    result = links[["fig_num", "quantity"]].merge(minifigs, on="fig_num", how="inner")
    result = result[["fig_num", "minifig_name", "minifig_parts", "quantity"]]
    return result.sort_values(["minifig_name", "fig_num"], ignore_index=True)


def minifigs_in_theme(lego: Mapping[str, pd.DataFrame], theme_id: int) -> pd.DataFrame:
    """Return every minifigure found in a set of one theme id, with how many of its sets.

    Columns: ``fig_num``, ``minifig_name``, ``sets``. Most widely used first.
    """
    sets, inventories = lego["sets"], lego["inventories"]
    set_nums = sets.loc[sets["theme_id"] == theme_id, "set_num"]
    theme_inventories = inventories.loc[inventories["set_num"].isin(set_nums), ["id", "set_num"]]
    links = lego["inventory_minifigs"].merge(
        theme_inventories, left_on="inventory_id", right_on="id", how="inner"
    )
    counts = links.groupby("fig_num")["set_num"].nunique().rename("sets").reset_index()
    result = counts.merge(
        _names(lego["minifigs"], "fig_num", "fig_num", "minifig_name"), on="fig_num", how="inner"
    )
    result = result[["fig_num", "minifig_name", "sets"]]
    return result.sort_values(["sets", "fig_num"], ascending=[False, True], ignore_index=True)


def sets_with_minifig(lego: Mapping[str, pd.DataFrame], fig_num: str) -> pd.DataFrame:
    """Return every set, in any inventory version, that includes one minifigure.

    Columns: ``set_num``, ``version``, ``set_name``, ``year``, ``quantity``. Oldest first.
    """
    links = lego["inventory_minifigs"]
    links = links.loc[links["fig_num"] == fig_num, ["inventory_id", "quantity"]]
    result = links.merge(
        lego["inventories"][["id", "set_num", "version"]],
        left_on="inventory_id",
        right_on="id",
        how="inner",
    )
    sets = lego["sets"][["set_num", "name", "year"]].rename(columns={"name": "set_name"})
    result = result.merge(sets, on="set_num", how="inner")
    result = result[["set_num", "version", "set_name", "year", "quantity"]]
    return result.sort_values(["year", "set_num", "version"], ignore_index=True)


def parts_list(lego: Mapping[str, pd.DataFrame], set_num: str, version: int = 1) -> pd.DataFrame:
    """Return every part and color in one inventory version of a set.

    Joins four tables: inventories, inventory parts, parts, and colors. Columns:
    ``part_num``, ``part_name``, ``color``, ``quantity``, ``is_spare``. Most pieces
    first.
    """
    lines = lego["inventory_parts"]
    lines = lines.loc[lines["inventory_id"].isin(_inventory_ids(lego, set_num, version))]
    result = lines.merge(
        _names(lego["parts"], "part_num", "part_num", "part_name"), on="part_num", how="inner"
    )
    result = result.merge(
        _names(lego["colors"], "id", "color_id", "color"), on="color_id", how="inner"
    )
    result = result[["part_num", "part_name", "color", "quantity", "is_spare"]]
    return result.sort_values(
        ["quantity", "part_num", "color"], ascending=[False, True, True], ignore_index=True
    )


def theme_roots(themes: pd.DataFrame, id_col: str = "id", parent_col: str = "parent_id"):
    """Return a map from every theme id to the id of its top-level theme.

    Themes form a tree through ``parent_id``: "City Police" points at "City".
    Rolling sets up to the top gives one row per product line.
    """
    parent = themes.set_index(id_col)[parent_col]
    root = pd.Series(themes[id_col].to_numpy(), index=themes[id_col].to_numpy())
    for _ in range(len(themes)):
        step = parent.reindex(root.to_numpy())
        has_parent = step.notna().to_numpy()
        if not has_parent.any():
            break
        root[has_parent] = step[has_parent].astype(root.dtype).to_numpy()
    return root.rename("root_id")


# General join tools


def key_coverage(
    left: pd.DataFrame,
    right: pd.DataFrame,
    left_on: str | Sequence[str],
    right_on: str | Sequence[str] | None = None,
) -> dict:
    """Check a join key before you join, and return what the join will find.

    Returns the share of left rows that find a match, the number of left keys with no
    match, and whether the right key is unique. If it is not, the join can copy left rows.
    ``left_missing_keys`` counts the left rows with a missing key. pandas joins a missing
    key to a missing key, so these rows count as matched when the right table also has one.
    """
    right_on = left_on if right_on is None else right_on
    left_cols = [left_on] if isinstance(left_on, str) else list(left_on)
    right_cols = [right_on] if isinstance(right_on, str) else list(right_on)
    left_keys = pd.MultiIndex.from_frame(left[left_cols])
    right_keys = pd.MultiIndex.from_frame(right[right_cols])
    matched = left_keys.isin(right_keys)
    return {
        "left_rows": len(left),
        "matched_share": float(matched.mean()) if len(left) else float("nan"),
        "unmatched_keys": int(left_keys[~matched].nunique()),
        "left_missing_keys": int(left[left_cols].isna().any(axis=1).sum()),
        "right_key_unique": bool(right_keys.is_unique),
    }


def chain_merge(
    tables: Mapping[str, pd.DataFrame], start: str, steps: Sequence[Mapping]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Run a chain of joins from ``tables[start]``; return the joined table and a log.

    Each step is a dict with ``table`` (a name in ``tables``) and ``left_on``. Optional:
    ``right_on`` (defaults to ``left_on``), ``how`` (default ``"inner"``), ``columns``
    (right-hand columns to keep, key included), ``suffix``, and ``validate`` (for example
    ``"many_to_one"``, which stops with an error if the right key repeats; see
    ``pandas.merge``). The log holds row counts and matches after each step, so it
    shows where rows are lost or copied. ``left_missing_keys`` is the number of rows whose
    key was missing going into that step.
    """
    frame = tables[start]
    log = [
        {
            "step": start,
            "rows": len(frame),
            "matched_share": 1.0,
            "left_missing_keys": 0,
            "right_key_unique": True,
        }
    ]
    for step in steps:
        right = tables[step["table"]]
        left_on = step["left_on"]
        right_on = step.get("right_on", left_on)
        if step.get("columns"):
            right = right[list(step["columns"])]
        coverage = key_coverage(frame, right, left_on, right_on)
        frame = frame.merge(
            right,
            left_on=left_on,
            right_on=right_on,
            how=step.get("how", "inner"),
            suffixes=("", step.get("suffix", f"_{step['table']}")),
            validate=step.get("validate"),
        )
        log.append(
            {
                "step": step["table"],
                "rows": len(frame),
                "matched_share": coverage["matched_share"],
                "left_missing_keys": coverage["left_missing_keys"],
                "right_key_unique": coverage["right_key_unique"],
            }
        )
    return frame, pd.DataFrame(log)


# Workbook tools


def normalize_name(name: str) -> str:
    """Return a name in lower case with underscores: ``"Castaway Details"`` -> ``"castaway_details"``."""
    return str(name).strip().lower().replace(" ", "_")


def normalize_names(tables: Mapping[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return the tables with sheet and column names trimmed, lower-cased, spaces as underscores.

    A column name that is a number, such as the year 2020, becomes the text ``"2020"``.
    """
    renamed = {}
    for name, df in tables.items():
        df = df.copy()
        df.columns = [normalize_name(column) for column in df.columns]
        renamed[normalize_name(name)] = df
    return renamed


def split_and_encode_letters(
    codes: pd.Series, positives: Sequence[str], names: Sequence[str]
) -> pd.DataFrame:
    """Return letter codes split into one 0/1 column per letter position.

    Position ``i`` is 1 when its letter equals ``positives[i]``, else 0. A missing code
    stays missing (``<NA>``) in every column, so a column's mean is the share of known
    codes. For four-letter personality types, ``positives="ENFP"`` encodes E/I, N/S,
    F/T, and P/J.
    """
    if len(positives) != len(names):
        raise ValueError(
            f"positives has {len(positives)} letters and names has {len(names)}, so they "
            "cannot be paired. Pass one name for each letter."
        )

    def split_and_encode(code):
        if pd.isnull(code):
            return [pd.NA] * len(names)
        if len(code) != len(positives):
            raise ValueError(
                f"The code {code!r} has {len(code)} letters and positives has "
                f"{len(positives)}, so the letters cannot be paired. Fix the code or set it "
                "to missing."
            )
        return [1 if code[i] == letter else 0 for i, letter in enumerate(positives)]

    encoded = codes.apply(split_and_encode)
    return pd.DataFrame(encoded.tolist(), index=codes.index, columns=list(names)).astype("Int8")
