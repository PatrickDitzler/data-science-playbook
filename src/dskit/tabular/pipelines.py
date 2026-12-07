"""Data preparation steps for each kind of column, bundled with the model."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler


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
    """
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
