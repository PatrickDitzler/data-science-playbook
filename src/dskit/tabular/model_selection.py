"""Compare and tune models with cross-validation (scoring on data held out in turn)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV, cross_val_score

from dskit import settings
from dskit.tabular.pipelines import make_pipeline


def compare_models(
    models: dict,
    X,
    y,
    preprocessor,
    *,
    cv: int | object | None = None,
    scoring: str = "neg_root_mean_squared_error",
) -> pd.DataFrame:
    """Score each model with cross-validation, with its preprocessing included.

    Returns one row per model: the score on each fold, their mean, and their spread.
    Errors (``neg_*`` scorers) show as positive numbers, so smaller is better.
    The best model comes first.

    A whole number for ``cv`` cuts the rows into folds in the order given, so the rows
    must not be in a meaningful order (sorted by date or by the target, say). Pass a
    shuffled splitter if they are.
    """
    cv = settings.CV_FOLDS if cv is None else cv
    # scikit-learn reports errors as negative numbers ("neg_..."),
    # so bigger is always better. Flip them back, so the table
    # shows plain positive errors.
    flip = scoring.startswith("neg_")
    rows = []
    for name, model in models.items():
        pipeline = make_pipeline(clone(preprocessor), model)
        scores = cross_val_score(pipeline, X, y, scoring=scoring, cv=cv, error_score="raise")
        if not np.isfinite(scores).all():
            raise ValueError(
                f"{name} has an undefined {scoring} score on a fold. Check the split and "
                "metric. For ROC AUC, every fold needs both classes."
            )
        if flip:
            scores = -scores
        rows.append({"model": name, "fold scores": scores.round(4), "mean": scores.mean(),
                     "std": scores.std()})  # fmt: skip
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values("mean", ascending=flip)


def tune(
    pipeline,
    param_grid,
    X,
    y,
    *,
    cv: int | object | None = None,
    scoring: str = "neg_root_mean_squared_error",
) -> GridSearchCV:
    """Try every setting in ``param_grid`` and return the fitted search.

    Keys need the ``model__`` prefix. As in :func:`compare_models`, the rows must not be
    in a meaningful order when ``cv`` is a whole number.
    """
    cv = settings.CV_FOLDS if cv is None else cv
    search = GridSearchCV(
        pipeline, param_grid=param_grid, scoring=scoring, cv=cv, verbose=0, error_score="raise"
    )
    search.fit(X, y)
    if not np.isfinite(search.cv_results_["mean_test_score"]).all():
        raise ValueError("At least one setting has an undefined score. Check the metric and folds.")
    return search


def _optional(module: str, class_name: str, **kwargs):
    import importlib

    try:
        return getattr(importlib.import_module(module), class_name)(**kwargs)
    except ImportError as exc:
        raise ImportError(
            f"{module} is not installed, and this model needs it. "
            "Run `uv sync --inexact --extra boosting`, then restart the notebook."
        ) from exc


def regressors(names: list[str], random_state: int = settings.SEED) -> dict:
    """Return regression models picked by short name, such as "linear" or "random_forest"."""
    from sklearn.dummy import DummyRegressor
    from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
    from sklearn.linear_model import Lasso, LinearRegression, Ridge
    from sklearn.svm import SVR

    factories = {
        "dummy": lambda: DummyRegressor(),
        "linear": lambda: LinearRegression(),
        "ridge": lambda: Ridge(),
        "lasso": lambda: Lasso(),
        "svr": lambda: SVR(),
        "random_forest": lambda: RandomForestRegressor(n_estimators=200, random_state=random_state),
        "hist_gb": lambda: HistGradientBoostingRegressor(random_state=random_state),
        "xgboost": lambda: _optional("xgboost", "XGBRegressor", random_state=random_state),
        "lightgbm": lambda: _optional(
            "lightgbm", "LGBMRegressor", random_state=random_state, verbose=-1
        ),
    }
    unknown = set(names) - set(factories)
    if unknown:
        raise KeyError(
            f"Unknown regressors {sorted(unknown)}: no model has that name. "
            f"Choose from {sorted(factories)}"
        )
    return {name: factories[name]() for name in names}


def classifiers(names: list[str], random_state: int = settings.SEED) -> dict:
    """Return classification models picked by short name, such as "logistic" or "tree"."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.svm import SVC
    from sklearn.tree import DecisionTreeClassifier

    factories = {
        "dummy": lambda: DummyClassifier(strategy="prior"),
        "logistic": lambda: LogisticRegression(max_iter=2000),
        "tree": lambda: DecisionTreeClassifier(max_depth=5, random_state=random_state),
        "svc": lambda: SVC(probability=True, random_state=random_state),
        "random_forest": lambda: RandomForestClassifier(
            n_estimators=200, random_state=random_state
        ),
        "hist_gb": lambda: HistGradientBoostingClassifier(random_state=random_state),
        "xgboost": lambda: _optional("xgboost", "XGBClassifier", random_state=random_state),
        "lightgbm": lambda: _optional(
            "lightgbm", "LGBMClassifier", random_state=random_state, verbose=-1
        ),
    }
    unknown = set(names) - set(factories)
    if unknown:
        raise KeyError(
            f"Unknown classifiers {sorted(unknown)}: no model has that name. "
            f"Choose from {sorted(factories)}"
        )
    return {name: factories[name]() for name in names}
