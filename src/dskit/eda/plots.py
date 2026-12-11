"""Plots for a first look at the data, used across many projects."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def target_vs_feature_grid(
    target_column: str,
    df: pd.DataFrame,
    columns_to_plot: list[str],
    kind: str,
    num_cols: int = 3,
    palette: str = "colorblind",
    show: bool = True,
):
    """Plot each column against ``target_column``, one small chart per column.

    ``kind`` says what the columns hold. "numeric" columns get a scatter with a trend
    line, to show the slope. "categorical" columns get a box plot, to compare groups.
    "ordinal" columns (ordered categories, such as low, medium, high) get a line of the
    mean. Returns the figure.
    """
    if kind not in {"numeric", "categorical", "ordinal"}:
        raise ValueError(
            f"kind is {kind!r}, which this plot does not handle. "
            "Use numeric, categorical, or ordinal."
        )
    num_rows = (len(columns_to_plot) + num_cols - 1) // num_cols
    fig, axes = plt.subplots(num_rows, num_cols, figsize=(5 * num_cols, 5 * num_rows))
    # One flat list of charts, so the loop can count through them
    axes = np.atleast_1d(axes).flatten()
    colors = sns.color_palette(palette)

    for i, column in enumerate(columns_to_plot):
        if kind == "numeric":
            sns.regplot(
                data=df,
                x=column,
                y=target_column,
                scatter_kws={"alpha": 0.3},
                ax=axes[i],
                color=colors[i % len(colors)],
            )
        elif kind == "categorical":
            box_by_group(df, column, target_column, ax=axes[i], palette=palette)
        else:
            sns.lineplot(
                data=df, x=column, y=target_column, ax=axes[i], color=colors[i % len(colors)]
            )

        axes[i].set_title(f"{column} vs {target_column}", fontsize=14, fontweight="bold")
        axes[i].set_xlabel(column)
        axes[i].set_ylabel(target_column)

    # The grid can have more slots than columns. Remove the empty ones.
    for j in range(len(columns_to_plot), len(axes)):
        fig.delaxes(axes[j])

    fig.tight_layout()
    if show:
        plt.show()
    return fig


def box_by_group(
    df: pd.DataFrame,
    x: str,
    y: str,
    *,
    ax=None,
    order=None,
    labels=None,
    palette: str = "colorblind",
):
    """Draw a box plot of ``y`` for each group in ``x``, one color per box; return the axes.

    Drawn with matplotlib directly, which keeps the output free of seaborn warnings.
    ``order`` sets the box order. ``labels`` renames the groups on the axis.
    """
    if ax is None:
        _, ax = plt.subplots(figsize=(6, 5))
    data = df[[x, y]].dropna()
    order = list(order) if order is not None else sorted(data[x].unique(), key=str)
    groups = [data.loc[data[x] == level, y].to_numpy() for level in order]
    tick_labels = [str(label) for label in (labels if labels is not None else order)]
    parts = ax.boxplot(groups, tick_labels=tick_labels, patch_artist=True, widths=0.6)
    for patch, color in zip(parts["boxes"], sns.color_palette(palette, len(groups)), strict=True):
        patch.set_facecolor(color)
    for median in parts["medians"]:
        median.set_color("black")
    ax.set_xlabel(x)
    ax.set_ylabel(y)
    return ax


def correlation_heatmap(df: pd.DataFrame, title: str = "Correlation heatmap", ax=None):
    """Draw a color grid of how strongly each pair of number columns moves together (-1 to 1)."""
    corr = df.select_dtypes("number").corr()
    if ax is None:
        _, ax = plt.subplots(figsize=(1.1 * len(corr) + 3, 0.8 * len(corr) + 2))
    sns.heatmap(corr, annot=True, cmap="coolwarm", fmt=".2f", vmin=-1, vmax=1, ax=ax)
    ax.set_title(title, fontsize=14, fontweight="bold")
    return ax


def residual_plot(y_true, y_pred, title: str = "Residuals", ax=None):
    """Plot prediction errors against predictions and return the axes.

    Points should scatter evenly around zero.
    """
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    if ax is None:
        _, ax = plt.subplots(figsize=(7, 5))
    ax.scatter(y_pred, y_true - y_pred, alpha=0.5)
    ax.axhline(0, color="black", linewidth=1, linestyle="--")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual - predicted")
    ax.set_title(title, fontsize=14, fontweight="bold")
    return ax


def confusion_heatmap(matrix, labels=None, title: str = "Confusion matrix", ax=None):
    """Draw a color grid of right and wrong predictions (a confusion matrix), with counts.

    A grid of shares, not whole-number counts, shows two decimals.
    """
    matrix = np.asarray(matrix)
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 4))
    fmt = "d" if np.issubdtype(matrix.dtype, np.integer) else ".2f"
    sns.heatmap(
        matrix, annot=True, fmt=fmt, cmap="Blues", cbar=False, ax=ax,
        xticklabels=labels if labels is not None else "auto",
        yticklabels=labels if labels is not None else "auto",
    )  # fmt: skip
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(title, fontsize=13, fontweight="bold")
    return ax


def forecast_comparison_plot(
    actual: pd.Series,
    forecasts: dict,
    *,
    split_at=None,
    title: str = "Forecasts against actual values",
    ylabel: str | None = None,
    ax=None,
    palette: str = "colorblind",
):
    """Plot the real values as a black line, with each named forecast on top; return the axes.

    ``split_at`` draws a dotted line where the held-back test period starts.
    """

    if ax is None:
        _, ax = plt.subplots(figsize=(11, 5))
    ax.plot(actual.index, actual.to_numpy(), color="black", marker="o", markersize=3,
            linewidth=1.5, label="actual")  # fmt: skip
    colors = sns.color_palette(palette, max(len(forecasts), 1))
    for color, (name, series) in zip(colors, forecasts.items(), strict=False):
        ax.plot(series.index, series.to_numpy(), color=color, linewidth=2, label=name)
    if split_at is not None:
        ax.axvline(split_at, color="gray", linestyle=":", linewidth=1.5)
    ax.set_title(title, fontsize=14, fontweight="bold")
    ax.set_ylabel(ylabel or (actual.name or ""))
    ax.legend(frameon=False)
    return ax
