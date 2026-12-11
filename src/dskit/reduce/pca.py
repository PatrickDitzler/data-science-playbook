"""Principal component analysis (PCA) written out step by step, plus plots.

PCA finds the few directions along which your data varies most. The steps:
standardize, build the covariance matrix, find its eigenvectors (the directions) and
eigenvalues (how much spread each holds), sort them, and project the data.
An eigenvector can point either way, so :func:`align_signs` picks one direction
before you compare with scikit-learn, which chooses its own.

Standardizing uses ``ddof=1`` to match ``np.cov``. Then the covariance matrix of the
standardized data equals the correlation matrix.
"""

from __future__ import annotations

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def check_can_scale(frame: pd.DataFrame, gaps: bool = True) -> None:
    """Raise a ``ValueError`` naming the columns that cannot be put on one scale.

    A column with the same value in every row has no spread to divide by. With ``gaps``,
    a column with a missing value is refused too.
    """
    constant = [str(column) for column in frame.columns if frame[column].nunique() <= 1]
    if constant:
        raise ValueError(
            f"These columns have the same value in every row: {constant}. A column with "
            "no spread cannot be scaled and cannot tell rows apart. Drop them."
        )
    missing = [str(column) for column in frame.columns if frame[column].isna().any()]
    if gaps and missing:
        raise ValueError(
            f"These columns have missing values: {missing}. The steps here cannot work "
            "around a gap. Fill the gaps or drop those rows first."
        )


def standardize(X, ddof: int = 1):
    """Return each column on one scale (0 = average), as a frame or array, as given.

    A column that never changes, or one with a missing value, raises a ``ValueError``
    that names it.
    """
    if isinstance(X, pd.DataFrame):
        X = X.astype(float)
        check_can_scale(X)
        return (X - X.mean()) / X.std(ddof=ddof)
    X = np.asarray(X, dtype=float)
    check_can_scale(pd.DataFrame(X, columns=[f"x{i}" for i in range(X.shape[1])]))
    return (X - X.mean(axis=0)) / X.std(axis=0, ddof=ddof)


def covariance_matrix(Z) -> np.ndarray:
    """Return how each pair of columns of ``Z`` varies together (the covariance matrix)."""
    return np.cov(np.asarray(Z, dtype=float), rowvar=False)


def sorted_eigen(covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return the eigenvalues, largest first, and their eigenvectors as columns.

    ``eigh`` is the solver for symmetric matrices, such as a covariance matrix.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(np.asarray(covariance, dtype=float))
    order = np.argsort(eigenvalues)[::-1]
    return eigenvalues[order], eigenvectors[:, order]


def align_signs(vectors: np.ndarray, reference: np.ndarray | None = None) -> np.ndarray:
    """Return the columns, flipped where needed so they always point the same way.

    With ``reference`` (same shape), each column is flipped to point the same way as
    its reference column. Without it, each column is flipped so its biggest entry is
    positive.
    """
    vectors = np.array(vectors, dtype=float, copy=True)
    if vectors.ndim == 1:
        return align_signs(vectors[:, None], None if reference is None else
                           np.asarray(reference)[:, None])[:, 0]  # fmt: skip
    if reference is not None:
        signs = np.sign(np.sum(vectors * np.asarray(reference, dtype=float), axis=0))
    else:
        rows = np.argmax(np.abs(vectors), axis=0)
        signs = np.sign(vectors[rows, np.arange(vectors.shape[1])])
    signs[signs == 0] = 1
    return vectors * signs


def project(Z, evecs: np.ndarray, n_components: int | None = None) -> np.ndarray:
    """Return each row's position on the main directions: standardized data times eigenvectors."""
    evecs = np.asarray(evecs)
    if n_components is not None:
        evecs = evecs[:, :n_components]
    return np.dot(np.asarray(Z, dtype=float), evecs)


@dataclass
class PCAResult:
    """Everything :func:`pca_from_scratch` works out.

    ``eigenvalues`` and ``explained_variance_ratio`` always cover every component, which
    is what a scree plot needs. ``components`` and ``scores`` hold only the
    ``n_components`` you asked to keep.
    """

    eigenvalues: np.ndarray
    components: np.ndarray  # eigenvectors as columns, sorted, signs aligned
    scores: np.ndarray
    explained_variance_ratio: np.ndarray
    feature_names: list[str]

    def loadings(self) -> pd.DataFrame:
        """Return how much each column feeds each component (rows = columns; PC1, PC2, ...).

        These are the eigenvector weights, so each component's weights square and sum
        to 1. Multiply a component's weights by the square root of its eigenvalue to get
        the correlation between each column and that component.
        """
        columns = [f"PC{i + 1}" for i in range(self.components.shape[1])]
        return pd.DataFrame(self.components, index=self.feature_names, columns=columns)


def pca_from_scratch(X, n_components: int | None = None, ddof: int = 1) -> PCAResult:
    """Run every PCA step and return the results in a :class:`PCAResult`.

    The steps: standardize, find directions, sort, align signs, project.
    """
    names = list(X.columns) if isinstance(X, pd.DataFrame) else [
        f"x{i}" for i in range(np.asarray(X).shape[1])
    ]  # fmt: skip
    Z = np.asarray(standardize(X, ddof=ddof))
    eigenvalues, eigenvectors = sorted_eigen(covariance_matrix(Z))
    # Rounding can leave a spread of zero a hair below zero. A spread is never negative.
    eigenvalues = np.clip(eigenvalues, 0, None)
    eigenvectors = align_signs(eigenvectors)
    n_kept = n_components or len(eigenvalues)
    return PCAResult(
        eigenvalues=eigenvalues,
        components=eigenvectors[:, :n_kept],
        scores=project(Z, eigenvectors, n_kept),
        explained_variance_ratio=eigenvalues / eigenvalues.sum(),
        feature_names=names,
    )


def explained_variance_table(eigenvalues) -> pd.DataFrame:
    """Return each component's eigenvalue, its share of the spread, and the running total."""
    eigenvalues = np.asarray(eigenvalues, dtype=float)
    ratio = eigenvalues / eigenvalues.sum()
    return pd.DataFrame(
        {"eigenvalue": eigenvalues, "variance_ratio": ratio, "cumulative": np.cumsum(ratio)},
        index=pd.Index([f"PC{i + 1}" for i in range(len(eigenvalues))], name="component"),
    )


def scree_plot(explained_variance_ratio, ax=None, title: str = "Scree plot"):
    """Draw a bar chart of how much of the spread each component holds; return the axes."""
    ratio = np.asarray(explained_variance_ratio, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    positions = np.arange(1, len(ratio) + 1)
    ax.bar(positions, ratio, color=sns.color_palette("colorblind")[0])
    ax.plot(positions, ratio, color="black", marker="o", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Share of total variance")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


def cumulative_variance_plot(
    explained_variance_ratio, threshold: float | None = 0.9, ax=None,
    title: str = "Cumulative explained variance",
):  # fmt: skip
    """Plot the share of spread kept as you keep more components; return the axes."""
    cumulative = np.cumsum(np.asarray(explained_variance_ratio, dtype=float))
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 4.5))
    positions = np.arange(1, len(cumulative) + 1)
    ax.plot(positions, cumulative, marker="o")
    if threshold is not None:
        ax.axhline(threshold, color="gray", linestyle="--", linewidth=1)
    ax.set_ylim(0, 1.05)
    ax.set_xticks(positions)
    ax.set_xlabel("Number of components")
    ax.set_ylabel("Cumulative share of variance")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


def embedding_scatter(coords, labels=None, ax=None, title: str = "", axis_prefix: str = "dim"):
    """Plot data squeezed to two dimensions (by PCA, t-SNE, and so on), colored by ``labels``."""

    coords = np.asarray(coords, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5.5))
    frame = pd.DataFrame({"x": coords[:, 0], "y": coords[:, 1]})
    if labels is not None:
        frame["label"] = np.asarray(labels).astype(str)
        sns.scatterplot(data=frame, x="x", y="y", hue="label", palette="colorblind",
                        alpha=0.7, s=20, ax=ax)  # fmt: skip
        ax.legend(title=getattr(labels, "name", None) or "label")
    else:
        ax.scatter(frame["x"], frame["y"], alpha=0.7, s=20)
    ax.set_xlabel(f"{axis_prefix} 1")
    ax.set_ylabel(f"{axis_prefix} 2")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax
