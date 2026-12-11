"""Data preparation steps for each kind of column, bundled with the model."""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler


def plain_gaps(X):
    """Return ``X`` with pandas' own gap marker (``pd.NA``) replaced by NaN.

    pandas "string" columns, and other pandas-only column types, mark a gap with
    ``pd.NA``, which scikit-learn cannot fill. Number columns are left as they are.
    """
    if not isinstance(X, pd.DataFrame):
        return X
    X = X.copy()
    for column in X.columns:
        dtype = X[column].dtype
        if dtype == object or not isinstance(dtype, np.dtype):
            as_objects = X[column].astype(object)
            X[column] = as_objects.where(as_objects.notna(), np.nan)
    return X


def _gap_step() -> FunctionTransformer:
    # A named function, not a lambda, so a fitted pipeline can still be saved with pickle
    return FunctionTransformer(plain_gaps, feature_names_out="one-to-one")


def numeric_pipeline(*extra_steps) -> Pipeline:
    """Return a pipeline that fills gaps with the median, runs extra steps, then scales.

    The gap-filler returns a DataFrame so extra steps can use column names.
    """
    steps = [("imputer", SimpleImputer(strategy="median").set_output(transform="pandas"))]
    steps += [(f"custom_{i}", step) for i, step in enumerate(extra_steps)]
    steps.append(("std_scaler", StandardScaler()))
    return Pipeline(steps)


def categorical_pipeline() -> Pipeline:
    """Return a pipeline that fills gaps with the most common value, then one-hot encodes.

    One-hot encoding gives each category its own 0/1 column.

    A category not seen in training gets all zeros.
    """
    return Pipeline(
        [
            ("plain_gaps", _gap_step()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("cat_encoder", OneHotEncoder(handle_unknown="ignore")),
        ]
    )


def ordinal_pipeline(categories="auto") -> Pipeline:
    """Return a pipeline that fills gaps with the most common value, then numbers categories.

    The numbers follow the order in ``categories``.

    A category not seen in training becomes -1.
    """
    return Pipeline(
        [
            ("plain_gaps", _gap_step()),
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "ord_encoder",
                OrdinalEncoder(
                    categories=categories, handle_unknown="use_encoded_value", unknown_value=-1
                ),
            ),
        ]
    )


def build_preprocessor(
    numeric: list[str],
    categorical: list[str] | None = None,
    ordinal: list[str] | None = None,
    *,
    numeric_steps: tuple = (),
    ordinal_categories="auto",
) -> ColumnTransformer:
    """Return a preprocessor that prepares each group of columns as suits its type.

    ``numeric_steps`` are extra steps, such as a feature builder, that run on number
    columns after gaps are filled and before scaling. Empty groups are skipped.
    A column may be in one group only.
    """
    groups = {"numeric": numeric, "categorical": categorical, "ordinal": ordinal}
    for (name_a, group_a), (name_b, group_b) in combinations(groups.items(), 2):
        shared = sorted(set(group_a or []) & set(group_b or []))
        if shared:
            raise ValueError(
                f"{shared} are in both {name_a} and {name_b}, so they would be prepared twice. "
                "List each column in one group only."
            )
    parts = []
    if numeric:
        parts.append(("num", numeric_pipeline(*numeric_steps), list(numeric)))
    if categorical:
        parts.append(("cat", categorical_pipeline(), list(categorical)))
    if ordinal:
        parts.append(("ord", ordinal_pipeline(ordinal_categories), list(ordinal)))
    if not parts:
        raise ValueError(
            "No columns were given, so there is nothing to prepare. "
            "Pass at least one of numeric, categorical, or ordinal."
        )
    # Return a full array, because some models (HistGradientBoosting*)
    # refuse sparse input.
    return ColumnTransformer(parts, sparse_threshold=0)


def make_pipeline(preprocessor, model) -> Pipeline:
    """Return the preprocessor and model bundled as one Pipeline.

    Bundled, the preparation learns from training rows only, so no test rows leak in.
    """
    return Pipeline([("prep", preprocessor), ("model", model)])
