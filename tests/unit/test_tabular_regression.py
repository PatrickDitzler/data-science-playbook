from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, root_mean_squared_error

from dskit.data import load_table, synthetic
from dskit.eda import plots, summaries
from dskit.tabular import metrics, model_selection, pipelines


@pytest.fixture
def students():
    return synthetic.make("student_performance", n=200)


NUMERIC = ["age", "absences", "G1", "G2"]
CATEGORICAL = ["school", "sex"]
ORDINAL = ["failures", "studytime"]


def test_build_preprocessor_shapes(students):
    preprocessor = pipelines.build_preprocessor(NUMERIC, CATEGORICAL, ORDINAL)
    encoded = preprocessor.fit_transform(students)
    # 4 one-hot columns: two schools and two sexes
    assert encoded.shape == (200, len(NUMERIC) + 4 + len(ORDINAL))
    with pytest.raises(ValueError):
        pipelines.build_preprocessor([], [], [])


def test_unknown_categories_do_not_fail(students):
    preprocessor = pipelines.build_preprocessor(NUMERIC, CATEGORICAL, ORDINAL).fit(students)
    new_rows = students.head(3).copy()
    new_rows["school"] = "XX"
    new_rows["failures"] = 9
    assert preprocessor.transform(new_rows).shape[0] == 3


def test_numeric_steps_run_between_imputer_and_scaler(students):
    from sklearn.preprocessing import FunctionTransformer

    drop_g1 = FunctionTransformer(lambda X: X.drop(columns=["G1"]))
    preprocessor = pipelines.build_preprocessor(NUMERIC, numeric_steps=(drop_g1,))
    assert preprocessor.fit_transform(students).shape[1] == len(NUMERIC) - 1


def test_compare_models_and_tune(students):
    X, y = students.drop(columns="G3"), students["G3"]
    preprocessor = pipelines.build_preprocessor(NUMERIC, CATEGORICAL, ORDINAL)
    table = model_selection.compare_models(
        model_selection.regressors(["dummy", "linear"]), X, y, preprocessor, cv=3
    )
    assert list(table.index) == ["linear", "dummy"]  # linear beats the mean on this data
    assert (table["mean"] > 0).all()

    grid = {"model__fit_intercept": [True, False]}
    search = model_selection.tune(
        pipelines.make_pipeline(preprocessor, LinearRegression()), grid, X, y, cv=2
    )
    options = [{"model__fit_intercept": choice} for choice in (True, False)]
    assert search.best_params_ in options


def test_model_factories():
    assert set(model_selection.regressors(["svr", "hist_gb"])) == {"svr", "hist_gb"}
    assert set(model_selection.classifiers(["logistic", "tree"])) == {"logistic", "tree"}
    with pytest.raises(KeyError):
        model_selection.regressors(["nope"])


def test_regression_report_matches_sklearn():
    rng = np.random.default_rng(0)
    y, predicted = rng.normal(size=50), rng.normal(size=50)
    report = metrics.regression_report(y, predicted)
    assert np.isclose(report["RMSE"], root_mean_squared_error(y, predicted))
    assert np.isclose(report["R2"], r2_score(y, predicted))
    # errors 0, 0, 0, 4: mean absolute error 1.0 (the median would be 0)
    assert metrics.regression_report([0, 0, 0, 4], [0, 0, 0, 0])["MAE"] == 1.0


def test_numeric_pipeline_fills_with_median_then_scales():
    X = pd.DataFrame({"a": [1.0, 2.0, 9.0, np.nan]})
    fitted = pipelines.numeric_pipeline().fit(X)
    # median of 1, 2, 9 is 2 (the mean would be 4)
    assert fitted.named_steps["imputer"].statistics_[0] == 2.0
    # the scaler leaves a column with standard deviation 1
    assert np.isclose(fitted.transform(X).std(), 1.0)


@pytest.mark.parametrize("kind", ["numeric", "categorical", "ordinal"])
def test_target_vs_feature_grid(students, kind):
    columns = {"numeric": NUMERIC, "categorical": CATEGORICAL, "ordinal": ORDINAL}[kind]
    fig = plots.target_vs_feature_grid("G3", students, columns, kind, num_cols=3, show=False)
    assert len(fig.axes) == len(columns)
    plt.close("all")


def test_other_plots(students):
    assert plots.correlation_heatmap(students[NUMERIC]).get_title()
    assert plots.residual_plot([1, 2, 3], [1.5, 2, 2.5]).get_xlabel() == "Predicted"
    assert plots.confusion_heatmap([[3, 1], [0, 4]], labels=["a", "b"]).get_ylabel() == "Actual"
    plt.close("all")


def test_summaries(students):
    table = summaries.describe_numeric(students)
    assert {"skew", "kurtosis", "missing"} <= set(table.columns)
    counts = summaries.value_counts_table(students, ["school"], top=1)
    assert len(counts) == 1 and counts["share"].iloc[0] > 0.5
    frame = students.copy()
    frame.loc[0, "age"] = None
    assert summaries.missing_table(frame).index.tolist() == ["age"]
    assert summaries.data_quality(frame)["missing cells"] == 1


def test_load_table_paths(tmp_path, students):
    path = tmp_path / "x.csv"
    students.to_csv(path, index=False)
    assert load_table(str(path)).shape == students.shape
    students.to_parquet(tmp_path / "x.parquet")
    assert load_table(tmp_path / "x.parquet").shape == students.shape
    assert load_table(students) is students
    with pytest.raises(ValueError):
        load_table(tmp_path / "x.json")


@pytest.mark.parametrize("dtype", ["string", object])
def test_text_columns_with_pd_na_gaps_are_filled(dtype):
    import pickle

    X = pd.DataFrame(
        {
            "n": [1.0, 2.0, 3.0, 4.0],
            "c": pd.Series(["a", pd.NA, "b", "a"], dtype=dtype),
            "o": pd.Series(["low", "high", pd.NA, "low"], dtype=dtype),
        }
    )
    preprocessor = pipelines.build_preprocessor(["n"], ["c"], ["o"])
    encoded = preprocessor.fit_transform(X)
    # the gap in "c" becomes the most common value "a": one-hot columns a and b
    assert encoded[:, 1:3].tolist() == [[1, 0], [1, 0], [0, 1], [1, 0]]
    assert list(preprocessor.get_feature_names_out()) == [
        "num__n",
        "cat__c_a",
        "cat__c_b",
        "ord__o",
    ]
    restored = pickle.loads(pickle.dumps(preprocessor))
    assert np.array_equal(restored.transform(X), encoded)
    assert X["c"].isna().sum() == 1  # the caller's table is not changed


def test_a_column_in_two_groups_is_rejected():
    with pytest.raises(ValueError, match="one group only"):
        pipelines.build_preprocessor(["age", "G1"], ["school", "age"])
    with pytest.raises(ValueError, match="categorical and ordinal"):
        pipelines.build_preprocessor(["age"], ["school"], ["school"])


def test_confusion_heatmap_shows_shares():
    ax = plots.confusion_heatmap([[0.75, 0.25], [0.1, 0.9]], labels=["a", "b"])
    assert [text.get_text() for text in ax.texts] == ["0.75", "0.25", "0.10", "0.90"]
    ax = plots.confusion_heatmap([[3, 1], [0, 4]])
    assert [text.get_text() for text in ax.texts] == ["3", "1", "0", "4"]
    plt.close("all")
