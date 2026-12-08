from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from sklearn.decomposition import PCA

from dskit.data import synthetic
from dskit.reduce import pca

COLS = ["displacement", "horsepower", "weight", "acceleration"]


@pytest.fixture
def cars():
    return synthetic.make("mpg", n=200).dropna()


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


def test_standardise_frame_and_array(cars):
    scaled = pca.standardise(cars[COLS])
    assert isinstance(scaled, pd.DataFrame)
    assert np.allclose(scaled.mean(), 0) and np.allclose(scaled.std(ddof=1), 1)
    scaled_array = pca.standardise(cars[COLS].to_numpy(), ddof=0)
    assert np.allclose(scaled_array.std(axis=0), 1)


def test_covariance_of_standardised_is_correlation(cars):
    scaled = pca.standardise(cars[COLS])
    assert np.allclose(pca.covariance_matrix(scaled), cars[COLS].corr().to_numpy())


def test_sorted_eigen_descending_and_valid(cars):
    covariance = pca.covariance_matrix(pca.standardise(cars[COLS]))
    eigenvalues, eigenvectors = pca.sorted_eigen(covariance)
    assert np.all(np.diff(eigenvalues) <= 0)
    assert np.allclose(covariance @ eigenvectors, eigenvectors * eigenvalues)


def test_align_signs_rules():
    vectors = np.array([[1.0, -0.2], [-3.0, 0.5]])
    aligned = pca.align_signs(vectors)
    assert np.allclose(aligned, [[-1.0, -0.2], [3.0, 0.5]])
    reference = np.array([[1.0, 0.0], [0.0, -1.0]])
    assert np.allclose(pca.align_signs(vectors, reference), [[1.0, 0.2], [-3.0, -0.5]])
    assert np.allclose(pca.align_signs(np.array([-2.0, 1.0])), [2.0, -1.0])


def test_matches_sklearn_after_sign_alignment(cars):
    result = pca.pca_from_scratch(cars[COLS], n_components=2)
    scaled = pca.standardise(cars[COLS]).to_numpy()
    sk_pca = PCA(n_components=2).fit(scaled)
    sk_components = pca.align_signs(sk_pca.components_.T, result.components)
    assert np.allclose(sk_components, result.components)
    sk_scores = pca.align_signs(sk_pca.transform(scaled), result.scores)
    assert np.allclose(sk_scores, result.scores)
    assert np.allclose(sk_pca.explained_variance_, result.eigenvalues[:2])
    assert np.allclose(sk_pca.explained_variance_ratio_, result.explained_variance_ratio[:2])
    assert np.allclose(pca.project(scaled, result.components), result.scores)


def test_result_tables(cars):
    result = pca.pca_from_scratch(cars[COLS])
    loadings = result.loadings()
    assert list(loadings.index) == COLS and loadings.columns[0] == "PC1"
    table = pca.explained_variance_table(result.eigenvalues)
    assert np.isclose(table["cumulative"].iloc[-1], 1.0)
    assert np.isclose(table["eigenvalue"].sum(), len(COLS))  # trace of a correlation matrix
    assert pca.pca_from_scratch(cars[COLS].to_numpy()).feature_names == ["x0", "x1", "x2", "x3"]
    assert pca.explained_variance_table([3.0, 1.0])["variance_ratio"].tolist() == [0.75, 0.25]


def test_plots_return_axes(cars):
    result = pca.pca_from_scratch(cars[COLS])
    ax = pca.scree_plot(result.explained_variance_ratio)
    assert ax.get_xlabel() == "Principal component"
    ax = pca.cumulative_variance_plot(result.explained_variance_ratio, threshold=0.9)
    assert ax.get_ylim()[1] > 1
    ax = pca.embedding_scatter(result.scores, cars["origin"].rename("origin"), title="t")
    assert ax.get_legend().get_title().get_text() == "origin"
    ax = pca.embedding_scatter(result.scores, axis_prefix="PC")
    assert ax.get_xlabel() == "PC 1"
