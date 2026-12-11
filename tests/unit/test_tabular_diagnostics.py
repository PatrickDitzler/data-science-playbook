from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import statsmodels.formula.api as smf
from sklearn.linear_model import LinearRegression

from dskit.data import synthetic
from dskit.tabular import diagnostics


@pytest.fixture
def credit():
    frame = synthetic.make("credit", n=200)
    frame["Student"] = (frame["Student"] == "Yes").astype(int)
    return frame


@pytest.fixture
def full_model(credit):
    return smf.ols("Balance ~ Income + Limit + Rating + Age + Student", data=credit).fit()


def test_vif_matches_one_over_one_minus_r2(credit, full_model):
    table = diagnostics.vif_table(full_model)
    assert "Intercept" not in table.index
    assert table.index[0] in {"Limit", "Rating"}  # the collinear pair tops the list
    others = ["Income", "Rating", "Age", "Student"]
    r2 = (
        LinearRegression()
        .fit(credit[others], credit["Limit"])
        .score(credit[others], credit["Limit"])
    )
    assert np.isclose(table.loc["Limit", "VIF"], 1 / (1 - r2))


def test_standardized_coefficients_match_scaled_fit(credit, full_model):
    features = ["Income", "Limit", "Rating", "Age", "Student"]
    table = credit[features + ["Balance"]]
    standardized = (table - table.mean()) / table.std()
    scaled = LinearRegression().fit(standardized[features], standardized["Balance"])
    betas = diagnostics.standardized_coefficients(full_model)
    assert np.allclose(betas[features].to_numpy(), scaled.coef_)


def test_standardized_residuals_and_plots(full_model):
    residuals = diagnostics.standardized_residuals(full_model)
    leverage = full_model.get_influence().hat_matrix_diag
    manual = full_model.resid / np.sqrt(full_model.scale * (1 - leverage))
    assert np.allclose(residuals, manual)
    axes = diagnostics.residual_diagnostic_plots(full_model, title="(test)")
    assert axes[1].get_ylabel() == "Standardized residuals"
    plt.close("all")


def test_prediction_table(credit, full_model):
    new_rows = credit.head(3)[["Income", "Limit", "Rating", "Age", "Student"]]
    table = diagnostics.prediction_table(full_model, new_rows)
    assert np.allclose(table["predicted"], full_model.predict(new_rows))
    assert (table["PI low"] < table["mean CI low"]).all()
    assert (table["PI high"] > table["mean CI high"]).all()

    narrow = diagnostics.prediction_table(full_model, new_rows, level=0.5)
    narrow_width = narrow["PI high"] - narrow["PI low"]
    assert (narrow_width < (table["PI high"] - table["PI low"])).all()


def test_iqr_outliers():
    values = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 100])
    low, high = diagnostics.iqr_fences(values)
    assert low == pytest.approx(3 - 1.5 * 4) and high == pytest.approx(7 + 1.5 * 4)
    mask = diagnostics.iqr_outliers(values)
    assert mask.tolist() == [False] * 8 + [True]
    assert diagnostics.iqr_outliers([1.0, 2.0, 3.0]).sum() == 0


def test_checks_work_on_a_model_fitted_on_numpy_arrays(credit):
    import statsmodels.api as sm

    columns = ["Income", "Limit", "Age"]
    design = sm.add_constant(credit[columns].to_numpy(float))
    array_model = sm.OLS(credit["Balance"].to_numpy(float), design).fit()
    frame_model = smf.ols("Balance ~ Income + Limit + Age", data=credit).fit()
    assert np.allclose(
        diagnostics.standardized_coefficients(array_model),
        diagnostics.standardized_coefficients(frame_model),
    )
    residuals = diagnostics.standardized_residuals(array_model)
    assert np.allclose(residuals, diagnostics.standardized_residuals(frame_model))
    assert list(residuals.index) == list(range(len(credit)))
    diagnostics.residual_diagnostic_plots(array_model)
    plt.close("all")


def test_vif_table_is_empty_with_no_predictors(credit):
    table = diagnostics.vif_table(smf.ols("Balance ~ 1", data=credit).fit())
    assert table.empty and list(table.columns) == ["VIF"]
