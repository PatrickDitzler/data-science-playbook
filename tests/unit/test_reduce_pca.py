from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from dskit.data import synthetic
from dskit.reduce import pca as rp

COLS = ["displacement", "horsepower", "weight", "acceleration"]


@pytest.fixture
def cars():
    return synthetic.make("mpg", n=200).dropna()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_standardise_frame_and_array(cars):
    z = rp.standardise(cars[COLS])
    assert isinstance(z, pd.DataFrame)
    assert np.allclose(z.mean(), 0) and np.allclose(z.std(ddof=1), 1)
    arr = rp.standardise(cars[COLS].to_numpy(), ddof=0)
    assert np.allclose(arr.std(axis=0), 1)


def test_covariance_of_standardised_is_correlation(cars):
    z = rp.standardise(cars[COLS])
    assert np.allclose(rp.covariance_matrix(z), cars[COLS].corr().to_numpy())


def test_sorted_eigen_descending_and_valid(cars):
    cov = rp.covariance_matrix(rp.standardise(cars[COLS]))
    evals, evecs = rp.sorted_eigen(cov)
    assert np.all(np.diff(evals) <= 0)
    assert np.allclose(cov @ evecs, evecs * evals)


def test_align_signs_rules():
    v = np.array([[1.0, -0.2], [-3.0, 0.5]])
    out = rp.align_signs(v)
    assert np.allclose(out, [[-1.0, -0.2], [3.0, 0.5]])
    ref = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(rp.align_signs(v, ref), [[1.0, 0.2], [-3.0, -0.5]])
    assert np.allclose(rp.align_signs(np.array([-2.0, 1.0])), [2.0, -1.0])


def test_matches_sklearn_after_sign_alignment(cars):
    result = rp.pca_from_scratch(cars[COLS], n_components=2)
    z = rp.standardise(cars[COLS]).to_numpy()
    sk = PCA(n_components=2).fit(z)
    sk_components = rp.align_signs(sk.components_.T, result.components)
    assert np.allclose(sk_components, result.components)
    sk_scores = rp.align_signs(sk.transform(z), result.scores)
    assert np.allclose(sk_scores, result.scores)
    assert np.allclose(sk.explained_variance_, result.eigenvalues[:2])
    assert np.allclose(sk.explained_variance_ratio_, result.explained_variance_ratio[:2])
    assert np.allclose(rp.project(z, result.components), result.scores)


def test_result_tables(cars):
    result = rp.pca_from_scratch(cars[COLS])
    loadings = result.loadings()
    assert list(loadings.index) == COLS and loadings.columns[0] == "PC1"
    table = rp.explained_variance_table(result.eigenvalues)
    assert np.isclose(table["cumulative"].iloc[-1], 1.0)
    assert np.isclose(table["eigenvalue"].sum(), len(COLS))  # trace of a correlation matrix
    assert rp.pca_from_scratch(cars[COLS].to_numpy()).feature_names == ["x0", "x1", "x2", "x3"]
    assert rp.explained_variance_table([3.0, 1.0])["variance_ratio"].tolist() == [0.75, 0.25]


def test_plots_return_axes(cars):
    result = rp.pca_from_scratch(cars[COLS])
    ax = rp.scree_plot(result.explained_variance_ratio)
    assert ax.get_xlabel() == "Principal component"
    ax = rp.cumulative_variance_plot(result.explained_variance_ratio, threshold=0.9)
    assert ax.get_ylim()[1] > 1
    ax = rp.embedding_scatter(result.scores, cars["origin"].rename("origin"), title="t")
    assert ax.get_legend().get_title().get_text() == "origin"
    ax = rp.embedding_scatter(result.scores, axis_prefix="PC")
    assert ax.get_xlabel() == "PC 1"
