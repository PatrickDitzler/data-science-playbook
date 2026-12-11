"""Explain single predictions with SHAP and LIME, as plain tables.

* **SHAP** splits one prediction into a contribution from each input. The
  contributions plus a base value (the average prediction) add up to the
  prediction. Averaged over many rows, they rank the inputs.
* **LIME** fits a small straight-line model on made-up rows drawn from the
  training data, weighted toward rows like the one explained, and reports that
  model's weights. It works on any model,
  including text models. It is random, so check that it is stable.

Both explain the model, not the world. A large contribution is not a cause, and
inputs that move together share credit in ways that can mislead.

Typical use::

    result = shap_values_for(model, X_test, background=X_train)
    shap_importance(result)                  # one row per input, largest first
    shap_row(result, 0)                      # contributions for the first row
    additivity_gap(result)                   # about 0 when the numbers add up
    lime_tabular_row(model, X_train, X_test.iloc[0], seed=0)
    lime_text(pipeline.predict_proba, "a slow, dull film", seed=0)
    lime_stability(lambda seed: lime_tabular_row(model, X_train, X_test.iloc[0], seed=seed))

Every function returns a pandas table. Plotting is up to you.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

from dskit import settings
from dskit._progress import plain_progress_bars

# shap imports tqdm.auto, which warns in Jupyter without ipywidgets
plain_progress_bars()

#: modules whose tree models SHAP's fast, exact tree explainer understands
TREE_MODULES = ("sklearn.tree", "sklearn.ensemble", "xgboost", "lightgbm")
#: the tree model classes in those modules whose output the tree explainer explains
TREE_CLASSES = frozenset(
    {
        "DecisionTreeClassifier", "DecisionTreeRegressor",
        "ExtraTreeClassifier", "ExtraTreeRegressor",
        "RandomForestClassifier", "RandomForestRegressor",
        "ExtraTreesClassifier", "ExtraTreesRegressor",
        "GradientBoostingClassifier", "GradientBoostingRegressor",
        "HistGradientBoostingClassifier", "HistGradientBoostingRegressor",
        "XGBClassifier", "XGBRegressor", "XGBRFClassifier", "XGBRFRegressor",
        "LGBMClassifier", "LGBMRegressor",
    }
)  # fmt: skip
#: rows of training data kept as SHAP's and LIME's picture of "typical" inputs
BACKGROUND_ROWS = 100


@dataclass
class ShapResult:
    """SHAP values for some rows, with what is needed to read them.

    ``values`` has one row per explained row and one column per input.
    ``base_value`` is the model's average output over the background rows.
    ``output`` names the unit: "probability", "log-odds", "softmax margin" or
    "prediction". Log-odds is the scale boosted models work on: 0 means a 50:50 chance,
    and each +1 multiplies the odds by about 2.7. A softmax margin is the same idea for a
    model with more than two classes: a raw score for one class against the others.
    ``model_output`` is the model's own output for each row, in that unit.
    """

    values: np.ndarray
    base_value: float
    feature_names: list[str]
    data: pd.DataFrame
    output: str
    model_output: np.ndarray


# --------------------------------------------------------------------------- SHAP


def is_tree_model(model) -> bool:
    """Return True for a single tree-based model (not a Pipeline) that SHAP explains exactly.

    Only the classes in ``TREE_CLASSES`` count: single trees, forests, and boosted trees.
    A model that combines other models, such as a voting or stacking model, does not.
    """
    return any(
        kind.__name__ in TREE_CLASSES and kind.__module__.startswith(TREE_MODULES)
        for kind in type(model).__mro__
    )


def _is_classifier(model) -> bool:
    """Return True when the model gives class probabilities."""
    return hasattr(model, "predict_proba")


def _pick_class(model, class_index):
    """Return which class to explain. Binary models default to the second class ("yes")."""
    if not _is_classifier(model):
        return None
    if class_index is not None:
        return class_index
    n_classes = len(getattr(model, "classes_", [0, 1]))
    if n_classes > 2:
        raise ValueError(
            f"The model has {n_classes} classes, so it is unclear which one to explain. "
            "Pass class_index to pick one."
        )
    return 1


class _Codes:
    """Turn text columns into whole-number codes and back.

    SHAP and LIME work on numbers. A Pipeline that encodes text columns itself still
    needs the raw categories, so the explainers see codes and the model sees text.
    """

    def __init__(self, frame: pd.DataFrame):
        self.columns = list(frame.columns)
        self.dtypes = frame.dtypes
        self.categories = {
            column: pd.Index(pd.unique(frame[column].dropna()))
            for column in frame.columns
            if not pd.api.types.is_numeric_dtype(frame[column])
            or pd.api.types.is_bool_dtype(frame[column])
        }

    def encode(self, frame: pd.DataFrame) -> np.ndarray:
        """Return ``frame`` as a number array, with text replaced by its codes."""
        encoded = frame[self.columns].copy()
        for column, categories in self.categories.items():
            encoded[column] = categories.get_indexer(encoded[column])  # unseen or missing -> -1
        return encoded.to_numpy(dtype=float)

    def decode(self, codes: np.ndarray) -> pd.DataFrame:
        """Return a number array as a table, with codes turned back into text."""
        frame = pd.DataFrame(np.asarray(codes, dtype=float), columns=self.columns)
        for column, categories in self.categories.items():
            if len(categories) == 0:  # a column with no value at all: every code is a gap
                frame[column] = pd.Series([None] * len(frame), dtype=object)
                continue
            code = frame[column].round().astype(int).clip(-1, len(categories) - 1)
            values = np.where(code >= 0, categories.to_numpy()[code.clip(0)], None)
            dtype = self.dtypes[column] if self.dtypes[column] != bool else object
            frame[column] = pd.Series(values, dtype=dtype)
        return frame

    @property
    def categorical_positions(self) -> list[int]:
        """Return the positions of the text columns."""
        return [self.columns.index(column) for column in self.categories]


def _predict_fn(model, class_index):
    """Return the model output to explain: a probability for classifiers, else the prediction."""
    if class_index is None:
        return model.predict
    return lambda X: model.predict_proba(X)[:, class_index]


def _tree_raw_output(model, X, class_index) -> tuple[np.ndarray, str]:
    """Return the tree model's own output in the unit TreeExplainer uses, and that unit."""
    module = type(model).__module__
    if class_index is None:
        return np.asarray(model.predict(X), dtype=float), "prediction"
    if module.startswith("xgboost"):
        raw = model.predict(X, output_margin=True)
    elif module.startswith("lightgbm"):
        raw = model.predict(X, raw_score=True)
    elif hasattr(model, "decision_function"):  # gradient boosting
        raw = model.decision_function(X)
    else:  # random forests and single trees explain probabilities
        return model.predict_proba(X)[:, class_index], "probability"
    raw = np.asarray(raw, dtype=float)
    if raw.ndim == 1:  # binary: the margin is the log-odds of the second class
        return (raw if class_index == 1 else -raw), "log-odds"
    return raw[:, class_index], "softmax margin"


def _select(values, base, class_index):
    """Return the SHAP values and base value for one class."""
    values = np.asarray(values)
    base = np.asarray(base, dtype=float)
    if values.ndim == 3:  # rows x inputs x classes
        values = values[:, :, class_index]
        base = base[class_index]
    elif class_index == 0 and base.size == 1 and values.ndim == 2:
        # binary model with one output (the second class): flip it to the first class
        values, base = -values, -base
    return values, float(np.ravel(base)[0] if base.ndim else base)


def shap_values_for(model, X: pd.DataFrame, *, background=None, class_index=None,
                    max_evals: int | None = None,
                    seed: int = settings.SEED) -> ShapResult:  # fmt: skip
    """Return SHAP values for every row of ``X``.

    Tree models (scikit-learn trees and ensembles, XGBoost, LightGBM) get SHAP's
    exact tree explainer, in the model's raw unit (log-odds for boosted binary
    classifiers, a softmax margin for multiclass ones). The tree explainer takes
    "typical" from the training data stored in the trees, so ``background`` is unused.
    Anything else, a Pipeline included, gets the general explainer on the raw inputs
    and explains the probability of ``class_index`` (or the prediction, for a
    regressor). ``background`` stands for "typical" inputs: pass training rows.
    Explain held-out rows, not training rows. Without ``background`` the general
    explainer takes "typical" from the rows of ``X`` and warns. With one row it
    raises ``ValueError``, since a row compared with itself gives all zeros.

    The general explainer swaps in background values one input at a time. So it can
    build unlikely rows, such as a third-class ticket with a first-class fare.
    With more than 10 inputs it samples orderings of the inputs: 10 by default, or
    ``max_evals // (2 * n_inputs + 1)``. Too few make each value noisy, and the
    additivity check cannot detect that, because the values add up either way.
    """
    import shap

    X = pd.DataFrame(X).reset_index(drop=True)
    class_index = _pick_class(model, class_index)

    if is_tree_model(model):
        try:
            explainer = shap.TreeExplainer(model)
        except Exception:  # noqa: BLE001 - a tree model SHAP cannot read: use the general way
            explainer = None
        if explainer is not None:
            explained = explainer(X, check_additivity=False)
            values, base = _select(explained.values, explainer.expected_value, class_index)
            model_output, unit = _tree_raw_output(model, X, class_index)
            return ShapResult(values, base, list(X.columns), X, unit, model_output)

    if background is None:
        if len(X) < 2:
            raise ValueError(
                "No background rows were given and X has one row, so the row would be "
                "compared with itself and every contribution would be 0. "
                "Pass background= with training rows."
            )
        warnings.warn(
            "No background rows were given, so the base value is the average prediction "
            "over the rows being explained, not over typical inputs. "
            "Pass background= with training rows.",
            stacklevel=2,
        )
        background = X
    background = pd.DataFrame(background)
    if len(background) > BACKGROUND_ROWS:
        background = background.sample(BACKGROUND_ROWS, random_state=seed)
    codes = _Codes(pd.concat([background, X]))
    predict = _predict_fn(model, class_index)

    def predict_codes(matrix):
        return np.asarray(predict(codes.decode(matrix)), dtype=float)

    masker = shap.maskers.Independent(codes.encode(background), max_samples=BACKGROUND_ROWS)
    n_inputs = X.shape[1]
    if n_inputs <= 10:
        explainer = shap.explainers.Exact(predict_codes, masker)
        explained = explainer(codes.encode(X), silent=True)
    else:
        explainer = shap.explainers.Permutation(predict_codes, masker, seed=seed)
        explained = explainer(
            codes.encode(X), max_evals=max_evals or 10 * (2 * n_inputs + 1), silent=True
        )
    base = float(np.ravel(explained.base_values)[0])
    unit = "probability" if class_index is not None else "prediction"
    return ShapResult(
        np.asarray(explained.values), base, list(X.columns), X, unit, predict_codes(codes.encode(X))
    )


def additivity_gap(result: ShapResult) -> float:
    """Return the largest gap between (base value + contributions) and the model's output.

    SHAP promises the contributions add up to the prediction. A gap near 0 confirms it.
    """
    total = result.base_value + result.values.sum(axis=1)
    return float(np.max(np.abs(total - result.model_output)))


def shap_importance(result: ShapResult) -> pd.DataFrame:
    """Return the mean absolute contribution of each input over the explained rows."""
    mean_abs = np.abs(result.values).mean(axis=0)
    table = pd.DataFrame({"feature": result.feature_names, "mean_abs_shap": mean_abs})
    table["share"] = table["mean_abs_shap"] / table["mean_abs_shap"].sum()
    return table.sort_values("mean_abs_shap", ascending=False, ignore_index=True)


def shap_row(result: ShapResult, row: int) -> pd.DataFrame:
    """Return the contributions for one explained row, largest push (up or down) first.

    The ``value`` column holds the input as given. ``contribution`` is in the
    unit named by ``result.output``.
    """
    table = pd.DataFrame(
        {
            "feature": result.feature_names,
            "value": result.data.iloc[row].to_numpy(),
            "contribution": result.values[row],
        }
    )
    order = table["contribution"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def shap_by_group(result: ShapResult, groups) -> pd.DataFrame:
    """Return the mean contribution of each input within each group: one column per group.

    Use it to say what pushes rows toward a class or a cluster.
    """
    frame = pd.DataFrame(result.values, columns=result.feature_names)
    # Group by the labels themselves, so an input that is itself named "group" is kept
    table = frame.groupby(np.asarray(groups)).mean().T
    return table.rename_axis(columns="group")


def dependence_table(result: ShapResult, feature: str) -> pd.DataFrame:
    """Return each row's value of ``feature`` next to its contribution, for a dependence plot."""
    position = result.feature_names.index(feature)
    return pd.DataFrame({feature: result.data[feature].to_numpy(),
                         "contribution": result.values[:, position]})  # fmt: skip


# --------------------------------------------------------------------------- LIME


def lime_tabular_row(model, X_train: pd.DataFrame, row, *, class_index=None,
                     num_features: int = 10, num_samples: int = 2000,
                     seed: int = settings.SEED) -> pd.DataFrame:  # fmt: skip
    """Return LIME's straight-line weight of each input for one tabular row.

    ``row`` is one row of raw inputs (a Series or a one-row DataFrame). Text
    columns are handled for you. A positive weight pushes the probability of
    ``class_index`` (or the prediction, for a regressor) up. ``rule`` says which
    range of the input LIME compared. LIME cannot handle gaps in number columns,
    so gaps are filled with the training median, for LIME only.

    LIME draws its made-up rows from the whole training data, not only near ``row``.
    Each number column is cut into four ranges, and a weight belongs to the range the
    row falls in. So the same input can get a different weight, even a different sign,
    for a row in another range.
    """
    from lime.lime_tabular import LimeTabularExplainer

    X_train = pd.DataFrame(X_train)
    row = row.to_frame().T if isinstance(row, pd.Series) else pd.DataFrame(row)
    numbers = X_train.select_dtypes("number").columns.difference(
        X_train.select_dtypes("bool").columns
    )
    medians = X_train[numbers].median()
    # Fill the row's gaps first: a whole-number training column cannot hold a gap
    row = row.fillna(medians)
    row = row.astype(X_train.dtypes.to_dict())  # a Series turned sideways loses its types
    X_train = X_train.fillna(medians)
    class_index = _pick_class(model, class_index)
    codes = _Codes(pd.concat([X_train, row]))
    # A gap in a text column has code -1, which LIME looks up as the last name.
    names = {
        codes.columns.index(column): [str(value) for value in categories] + ["(missing)"]
        for column, categories in codes.categories.items()
    }
    explainer = LimeTabularExplainer(
        codes.encode(X_train),
        feature_names=codes.columns,
        categorical_features=codes.categorical_positions,
        categorical_names=names,
        mode="classification" if class_index is not None else "regression",
        discretize_continuous=True,
        random_state=seed,
    )

    if class_index is None:

        def predict(matrix):
            return np.asarray(model.predict(codes.decode(matrix)), dtype=float)

        label = None
    else:

        def predict(matrix):
            return model.predict_proba(codes.decode(matrix))

        label = class_index

    explanation = explainer.explain_instance(
        codes.encode(row)[0], predict, num_features=num_features, num_samples=num_samples,
        labels=(label,) if label is not None else (0,),
    )  # fmt: skip
    pairs = explanation.as_map()[label if label is not None else 1]
    rules = dict(explanation.as_list(label=label if label is not None else 1))
    rule_names = list(rules)
    table = pd.DataFrame(
        {
            "feature": [codes.columns[position] for position, _ in pairs],
            "rule": [rule_names[i] for i in range(len(pairs))],
            "weight": [weight for _, weight in pairs],
        }
    )
    return table.reindex(table["weight"].abs().sort_values(ascending=False).index).reset_index(
        drop=True
    )


def lime_text(predict_proba, text: str, *, class_index: int = 1, num_features: int = 10,
              num_samples: int = 1000, seed: int = settings.SEED) -> pd.DataFrame:  # fmt: skip
    """Return the words that pushed one text's prediction most, as LIME finds them.

    ``predict_proba`` takes a list of texts and returns class probabilities, as a
    scikit-learn text Pipeline does. A positive weight pushes toward ``class_index``.
    LIME drops words at random and watches the prediction, so long texts need more
    ``num_samples`` and more time. Text with no words gives an empty table.
    """
    from lime.lime_text import LimeTextExplainer

    if not re.search(r"\w", text):  # nothing for LIME to drop
        return pd.DataFrame({"word": pd.Series(dtype=str), "weight": pd.Series(dtype=float)})

    explainer = LimeTextExplainer(random_state=seed, bow=True)
    explanation = explainer.explain_instance(
        text, lambda texts: np.asarray(predict_proba(list(texts))),
        labels=(class_index,), num_features=num_features, num_samples=num_samples,
    )  # fmt: skip
    pairs = explanation.as_list(label=class_index)
    return pd.DataFrame(pairs, columns=["word", "weight"])


def lime_stability(explain_once, seeds=range(5), *, top: int = 3) -> pd.DataFrame:
    """Run a LIME explanation once per seed and return how well the top inputs agree.

    ``explain_once(seed)`` returns a table from :func:`lime_tabular_row` or
    :func:`lime_text`. The result has one row per pair of seeds: how many of each
    run's ``top`` inputs the other run also has in its top, as a share. With fewer
    than ``top`` inputs, the share is of the inputs there are. A mean near 1 means the
    explanation is stable. Below about 0.7, do not trust it.
    """
    tops = {}
    for seed in seeds:
        table = explain_once(seed)
        key = "feature" if "feature" in table.columns else "word"
        tops[seed] = list(table[key].head(top))
    rows = []
    for seed_a, seed_b in combinations(tops, 2):
        shared = len(set(tops[seed_a]) & set(tops[seed_b]))
        n = max(1, min(len(tops[seed_a]), len(tops[seed_b])))
        rows.append({"seed_a": seed_a, "seed_b": seed_b, "top": n, "shared": shared,
                     "agreement": shared / n})  # fmt: skip
    return pd.DataFrame(rows)


def lime_weight_spread(explain_once, seeds=range(5)) -> pd.DataFrame:
    """Return how much each LIME weight moves between seeds.

    :func:`lime_stability` checks only which names come top. A weight can still swing
    from positive to negative between runs. This table has one row per input or word:
    mean, lowest and highest weight, and ``same_sign``, the share of runs that agree
    with the mean's sign. A weight whose range crosses zero is noise: say so, or
    raise ``num_samples``.
    """
    tables = []
    for seed in seeds:
        table = explain_once(seed)
        key = "feature" if "feature" in table.columns else "word"
        tables.append(table.set_index(key)["weight"].rename(seed))
    weights = pd.concat(tables, axis=1).fillna(0.0)
    mean = weights.mean(axis=1)
    spread = pd.DataFrame(
        {
            "mean": mean,
            "low": weights.min(axis=1),
            "high": weights.max(axis=1),
            "same_sign": np.sign(weights).eq(np.sign(mean), axis=0).mean(axis=1),
        }
    )
    spread.index.name = key
    return spread.reindex(mean.abs().sort_values(ascending=False).index).reset_index()


def top_inputs_agree(shap_table: pd.DataFrame, other: pd.DataFrame, *, top: int = 3,
                     column: str = "feature") -> float:  # fmt: skip
    """Return the share of SHAP's ``top`` inputs that are also in the other ranking's top.

    Use it to compare SHAP with permutation importance or with LIME. With fewer than
    ``top`` inputs in either table, the share is of the inputs there are.
    """
    shap_top = list(shap_table[column].head(top))
    other_top = list(other[column].head(top))
    return len(set(shap_top) & set(other_top)) / max(1, min(len(shap_top), len(other_top)))
