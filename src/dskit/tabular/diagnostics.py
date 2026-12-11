"""Checks for a straight-line (least squares) regression fitted with statsmodels.

Each function takes a fitted statsmodels result, from ``smf.ols(...).fit()`` or
``sm.OLS(...).fit()``, so the same checks work on any linear model:

* ``vif_table``: flags predictors that overlap so much they blur each other's effect;
* ``standardized_coefficients``: slopes on a common scale, so you can compare them;
* ``residual_diagnostic_plots``: two plots of the residuals (the prediction errors);
* ``prediction_table``: predictions with ranges for the mean and for one new case;
* ``iqr_outliers``: values far outside the middle half of the data.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st
from statsmodels.stats.outliers_influence import variance_inflation_factor


def _design(results) -> pd.DataFrame:
    model = results.model
    return pd.DataFrame(model.exog, columns=model.exog_names)


def _predictors(design: pd.DataFrame) -> list[str]:
    return [column for column in design.columns if column not in {"Intercept", "const"}]


def vif_table(results) -> pd.DataFrame:
    """Return the variance inflation factor (VIF) of every predictor, largest first.

    VIF shows how well the other predictors can predict this one: 1 / (1 - R2).
    Look at anything above 5. Above 10 usually means two predictors measure the same thing.
    A model with no predictors, only an intercept, gives an empty table.
    """
    design = _design(results)
    rows = [
        {"predictor": column, "VIF": variance_inflation_factor(design.to_numpy(), i)}
        for i, column in enumerate(design.columns)
        if column in _predictors(design)
    ]
    table = pd.DataFrame(rows, columns=["predictor", "VIF"]).astype({"VIF": float})
    return table.set_index("predictor").sort_values("VIF", ascending=False)


def standardized_coefficients(results) -> pd.Series:
    """Return the slopes on a common scale: ``b * sd(x) / sd(y)``.

    Each says how many standard deviations y moves when x moves by one standard deviation.
    Dummy (0/1) columns are scaled like any other column.
    """
    design = _design(results)
    y_sd = np.std(results.model.endog, ddof=1)
    predictors = _predictors(design)
    x_sd = design[predictors].std(ddof=1)
    # A model fitted on NumPy arrays keeps its slopes in a plain array, with no names
    params = pd.Series(np.asarray(results.params), index=results.model.exog_names)
    return (params[predictors] * x_sd / y_sd).rename("standardized")


def standardized_residuals(results) -> pd.Series:
    """Return each residual divided by its own standard error, so all are on one scale."""
    values = results.get_influence().resid_studentized_internal
    # A model fitted on NumPy arrays has no row labels, so the rows are numbered from 0
    index = getattr(results.fittedvalues, "index", None)
    return pd.Series(values, index=index, name="standardized residual")


def residual_diagnostic_plots(results, title: str = "", axes=None):
    """Plot residuals against predictions, and a QQ plot that checks they look normal.

    Returns the axes.
    """
    if axes is None:
        _, axes = plt.subplots(1, 2, figsize=(12, 5))
    fitted = np.asarray(results.fittedvalues)
    axes[0].scatter(fitted, np.asarray(results.resid), alpha=0.5)
    axes[0].axhline(0, color="black", linestyle="--", linewidth=1)
    axes[0].set_xlabel("Predicted values")
    axes[0].set_ylabel("Residuals")
    axes[0].set_title(f"Residuals vs predicted {title}".strip(), fontsize=13, fontweight="bold")

    (theoretical, ordered), (slope, intercept, _) = st.probplot(standardized_residuals(results))
    axes[1].scatter(theoretical, ordered, alpha=0.5)
    axes[1].plot(theoretical, slope * theoretical + intercept, color="red", linewidth=1.5)
    axes[1].set_xlabel("Normal scores")
    axes[1].set_ylabel("Standardized residuals")
    axes[1].set_title(f"Normal QQ plot {title}".strip(), fontsize=13, fontweight="bold")
    return axes


def prediction_table(results, new_data: pd.DataFrame, level: float = 0.95) -> pd.DataFrame:
    """Return predictions for ``new_data``, with two ranges.

    The confidence interval (CI) covers the average outcome. The wider prediction
    interval (PI) covers a single new case.
    """
    frame = results.get_prediction(new_data).summary_frame(alpha=1 - level)
    frame = frame.rename(
        columns={"mean": "predicted", "mean_ci_lower": "mean CI low", "mean_ci_upper": "mean CI high",
                 "obs_ci_lower": "PI low", "obs_ci_upper": "PI high"}
    )  # fmt: skip
    frame.index = new_data.index
    return frame.drop(columns="mean_se")


def iqr_fences(values, k: float = 1.5) -> tuple[float, float]:
    """Return the outlier cut-offs ``Q1 - k * IQR`` and ``Q3 + k * IQR``.

    IQR is the width of the middle half of the data.
    """
    q1, q3 = np.nanpercentile(np.asarray(values, dtype=float), [25, 75])
    iqr = q3 - q1
    return float(q1 - k * iqr), float(q3 + k * iqr)


def iqr_outliers(values, k: float = 1.5) -> pd.Series:
    """Return True where a value falls outside the IQR cut-offs."""

    series = values if isinstance(values, pd.Series) else pd.Series(values)
    low, high = iqr_fences(series, k)
    return (series < low) | (series > high)
