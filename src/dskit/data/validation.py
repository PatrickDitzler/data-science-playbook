"""Check a template's input contract before sampling, splitting, or fitting."""

from __future__ import annotations

import pandas as pd

from dskit import settings


def check_columns(frame: pd.DataFrame, inputs: list[str], target: str | None) -> None:
    """Reject ambiguous column choices. Timing and indirect copies still need review."""
    if not isinstance(frame, pd.DataFrame) or frame.empty:
        raise ValueError("Expected one table with rows. Check DATA and any filters.")
    if not frame.columns.is_unique:
        raise ValueError("Column names repeat. Give each column a distinct name.")
    if not inputs or len(inputs) != len(set(inputs)):
        raise ValueError("List at least one input column and list each input only once.")
    if target is not None and target in inputs:
        raise ValueError(f"The target {target!r} is also an input. Remove it from the inputs.")
    required = inputs if target is None else [*inputs, target]
    missing = [column for column in required if column not in frame]
    if missing:
        raise ValueError(f"Missing columns {missing}. Check DATA and the names in CONFIG.")


def exploration_rows(
    frame: pd.DataFrame,
    inputs: list[str],
    *,
    label: str | None = None,
    drop_incomplete: bool = False,
) -> pd.DataFrame:
    """Keep comparison labels separate and require an explicit choice about gaps."""
    check_columns(frame, inputs, label)
    incomplete = frame[inputs].isna().any(axis=1)
    if incomplete.all():
        raise ValueError("Every row has a missing input. Check the columns before continuing.")
    if incomplete.any() and drop_incomplete is not True:
        raise ValueError(
            f"{incomplete.sum():,} of {len(frame):,} rows have missing inputs. Check who would "
            "be left out. Set DROP_INCOMPLETE to True only if the exclusions are agreed."
        )
    return frame.loc[~incomplete].reset_index(drop=True)


def check_model_table(frame: pd.DataFrame, config: dict) -> None:
    """Validate the shared settings for tabular prediction and experiment templates."""
    target = config["TARGET"]
    inputs = config["NUMERIC"] + config["CATEGORICAL"] + list(config.get("ORDINAL", {}))
    check_columns(frame, inputs, target)
    if "METRIC" in config and config["METRIC"] not in ("accuracy", "roc_auc"):
        raise ValueError("Unknown METRIC. These experiments support only accuracy and roc_auc.")
    if "TRIES" in config:
        tries = config["TRIES"]
        if not tries or tries[0]["model"] != "dummy":
            raise ValueError("Start TRIES with the dummy baseline to measure the gain.")
        if any(trial["columns"] not in ("numeric", "all") for trial in tries):
            raise ValueError("Set columns in each try to 'numeric' or 'all'.")
    labels = frame[target]
    if labels.isna().any():
        raise ValueError(
            f"{labels.isna().sum()} rows have no target. Check why and agree on how to "
            "handle these rows before fitting. Do not guess the missing answers."
        )
    if "POSITIVE_LABEL" in config and (
        labels.nunique() != 2 or not labels.eq(config["POSITIVE_LABEL"]).any()
    ):
        raise ValueError(
            "A yes/no model needs exactly two labels including POSITIVE_LABEL. "
            "Check its value and type, or use the multiclass template."
        )


def marked_split(
    frame: pd.DataFrame, column: str, *, test_limit: int | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate all assignments before any practice sampling within the test set."""
    if column not in frame:
        raise ValueError("SPLIT_COLUMN is missing. Check the column name and the source file.")
    marks = frame[column].astype("string").str.strip().str.lower()
    if marks.isna().any() or set(marks) != {"train", "test"}:
        raise ValueError(
            "SPLIT_COLUMN needs both train and test rows, with no other or missing values. "
            "Check the assignments before fitting."
        )
    test = frame[marks == "test"]
    if test_limit is not None:
        if test_limit < 1:
            raise ValueError("test_limit must be positive.")
        if len(test) > test_limit:
            test = test.sample(n=test_limit, random_state=settings.SEED)
    return frame[marks == "train"], test
