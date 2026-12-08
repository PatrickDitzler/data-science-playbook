"""Rules for the small samples kept in git under ``data/sample/``.

Only datasets whose license allows sharing have ``commit_sample = true``.
"""

from __future__ import annotations

import pandas as pd

from dskit import settings
from dskit.data import registry

SAMPLE_ROWS = {"brfss_2021": 20_000, "imdb_reviews": 500, "adult_income": 2_000}
LEGO_SETS = 500


def _lego_subset(tables: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    """Return the LEGO tables cut to ``LEGO_SETS`` sets, with every link between tables intact."""
    sets = tables["sets"]
    with_minifigs = tables["inventories"].merge(
        tables["inventory_minifigs"], left_on="id", right_on="inventory_id"
    )
    minifig_sets = (
        with_minifigs["set_num"]
        .drop_duplicates()
        .sample(n=LEGO_SETS // 2, random_state=settings.SEED)
    )
    others = sets.loc[~sets["set_num"].isin(minifig_sets), "set_num"].sample(
        n=LEGO_SETS - len(minifig_sets), random_state=settings.SEED
    )
    keep_sets = sets[sets["set_num"].isin(pd.concat([minifig_sets, others]))]
    inventories = tables["inventories"][tables["inventories"]["set_num"].isin(keep_sets["set_num"])]
    inventory_ids = inventories["id"]
    inventory_parts = tables["inventory_parts"][
        tables["inventory_parts"]["inventory_id"].isin(inventory_ids)
    ]
    inventory_minifigs = tables["inventory_minifigs"][
        tables["inventory_minifigs"]["inventory_id"].isin(inventory_ids)
    ]
    inventory_sets = tables["inventory_sets"][
        tables["inventory_sets"]["inventory_id"].isin(inventory_ids)
    ]
    parts = tables["parts"][tables["parts"]["part_num"].isin(inventory_parts["part_num"])]
    elements = tables["elements"][tables["elements"]["part_num"].isin(parts["part_num"])]
    relationships = tables["part_relationships"][
        tables["part_relationships"]["child_part_num"].isin(parts["part_num"])
        & tables["part_relationships"]["parent_part_num"].isin(parts["part_num"])
    ]
    return {
        "themes": tables["themes"],
        "colors": tables["colors"],
        "part_categories": tables["part_categories"],
        "parts": parts,
        "part_relationships": relationships,
        "elements": elements,
        "sets": keep_sets,
        "minifigs": tables["minifigs"][
            tables["minifigs"]["fig_num"].isin(inventory_minifigs["fig_num"])
        ],
        "inventories": inventories,
        "inventory_parts": inventory_parts,
        "inventory_sets": inventory_sets,
        "inventory_minifigs": inventory_minifigs,
    }


def make_sample(name: str, data):
    """Return the small sample of ``data`` that gets saved to git for dataset ``name``."""
    dataset = registry.get(name)
    if not dataset.commit_sample:
        raise ValueError(
            f"{name} cannot be shared in git: its license does not allow it "
            "(commit_sample = false in datasets.toml). Keep its data in data/raw only."
        )
    if name == "lego":
        return _lego_subset(data)
    if name == "imdb_reviews":
        test = data[data["split"] == "test"]
        return pd.concat(
            [
                group.sample(n=SAMPLE_ROWS[name] // 2, random_state=settings.SEED)
                for _, group in test.groupby("label")
            ]
        ).reset_index(drop=True)
    rows = SAMPLE_ROWS.get(name)
    if rows and len(data) > rows:
        return data.sample(n=rows, random_state=settings.SEED).sort_index().reset_index(drop=True)
    return data
