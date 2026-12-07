"""One look for every chart in the app.

The colors come from the theme in app/.streamlit/config.toml, so matplotlib charts match
Streamlit's own charts. Lines also differ by dash pattern, and groups by marker, so a
chart still reads without telling colors apart.
"""

from __future__ import annotations

import tomllib
from contextlib import contextmanager
from functools import cache

import matplotlib as mpl
import streamlit as st
from content import ROOT
from cycler import cycler

LINE_STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1, 1, 1)), (0, (8, 2)), (0, (1, 3)), "-"]
MARKERS = ["o", "s", "^", "D", "v", "P", "X", "*"]


@cache
def theme() -> dict:
    """Return the app's theme settings, read once from app/.streamlit/config.toml."""
    return tomllib.loads((ROOT / "app" / ".streamlit" / "config.toml").read_text(encoding="utf-8"))


def palette() -> list[str]:
    """Return the shared colors for categories, in order."""
    return theme()["theme"]["chartCategoricalColors"]


def mode() -> str:
    """Return 'dark' or 'light', the theme the reader is using."""
    try:
        return "dark" if st.context.theme.type == "dark" else "light"
    except AttributeError:  # outside a running app
        return "light"


def colors() -> dict:
    """Return the background, text, and border colors for the reader's theme."""
    return theme()["theme"][mode()]


def ink() -> str:
    """Return the color for an actual-values line, reference lines, and text."""
    return colors()["textColor"]


@contextmanager
def chart_style():
    """Draw the charts inside this block in the app's style."""
    c = colors()
    palette_colors = palette()
    with mpl.rc_context(
        {
            "axes.prop_cycle": cycler(color=palette_colors) + cycler(linestyle=LINE_STYLES),
            "figure.facecolor": c["backgroundColor"],
            "axes.facecolor": c["backgroundColor"],
            "savefig.facecolor": c["backgroundColor"],
            "axes.edgecolor": c["borderColor"],
            "axes.labelcolor": c["textColor"],
            "axes.titlecolor": c["textColor"],
            "text.color": c["textColor"],
            "xtick.color": c["textColor"],
            "ytick.color": c["textColor"],
            "grid.color": c["borderColor"],
            "axes.grid": True,
            "grid.linewidth": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "legend.frameon": False,
            "legend.fontsize": 9,
            "lines.linewidth": 2,
            "font.size": 10,
        }
    ):
        yield


def cluster_scatter(scaled, labels, ax) -> None:
    """Plot rows on the two main directions of spread (principal components, PCA).

    Each group has a color, a marker, and its number written at its center.

    This draws the same picture as dskit's pca_cluster_scatter, in the app's colors.
    """
    import numpy as np
    from sklearn.decomposition import PCA

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(scaled)
    names = np.asarray(labels).astype(str)
    palette_colors = palette()
    for i, name in enumerate(sorted(set(names), key=lambda v: (len(v), v))):
        rows = coords[names == name]
        color, marker = palette_colors[i % len(palette_colors)], MARKERS[i % len(MARKERS)]
        ax.scatter(*rows.T, s=16, alpha=0.55, color=color, marker=marker, label=name)
        ax.annotate(
            name,
            rows.mean(axis=0),
            ha="center",
            va="center",
            fontweight="bold",
            color=colors()["backgroundColor"],
            bbox={"boxstyle": "circle", "facecolor": color, "edgecolor": ink()},
        )
    ratio = pca.explained_variance_ratio_
    ax.set_xlabel(f"strongest pattern ({ratio[0]:.0%} of the spread)")
    ax.set_ylabel(f"second pattern ({ratio[1]:.0%} of the spread)")
    ax.set_title("Employees placed by the two strongest patterns")
    ax.legend(title="group", markerscale=1.5)


def fix_black(ax) -> None:
    """Recolor black lines in the theme's text color, since shared helpers draw some in black."""
    for line in ax.get_lines():
        if mpl.colors.same_color(line.get_color(), "black"):
            line.set_color(ink())
    legend = ax.get_legend()
    if legend is not None:
        for handle in legend.legend_handles:
            if hasattr(handle, "get_color") and mpl.colors.same_color(handle.get_color(), "black"):
                handle.set_color(ink())


def push_bars(ax, labels, values, *, xlabel: str, title: str) -> None:
    """Draw horizontal bars that push right (up) or left (down) from zero, the largest on top.

    Bars that push up take the first palette color and bars that push down the second.
    Each bar also carries its signed value, so the chart reads without the colors.
    """
    up, down = palette()[0], palette()[1]
    labels, values = list(labels)[::-1], [float(v) for v in values][::-1]
    bars = ax.barh(labels, values, color=[up if v >= 0 else down for v in values], height=0.6)
    ax.bar_label(bars, labels=[f"{v:+.1f}" for v in values], padding=3, color=ink())
    ax.axvline(0, color=ink(), linewidth=1, linestyle="-")
    reach = max((abs(v) for v in values), default=1) or 1
    ax.set_xlim(-reach * 1.35, reach * 1.35)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")


def rank_bars(ax, labels, values, *, xlabel: str, title: str) -> None:
    """Draw horizontal bars for a ranking, the largest on top, each with its value."""
    labels, values = list(labels)[::-1], [float(v) for v in values][::-1]
    bars = ax.barh(labels, values, color=palette()[0], height=0.6)
    ax.bar_label(bars, labels=[f"{v:.1f}" for v in values], padding=3, color=ink())
    ax.set_xlim(0, max(values, default=1) * 1.2 or 1)
    ax.grid(axis="y", visible=False)
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left")
