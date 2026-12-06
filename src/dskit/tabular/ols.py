"""The error total that least squares makes small, for the hand-built regression lesson.

Least squares picks the line ``y = slope * x + intercept`` that makes the squared
prediction errors as small as possible. ``sse`` is that error total for one line.
``sse_curve`` and ``sse_surface`` compute it over a range of lines, so you can plot the
valley whose lowest point is the best line.
"""

from __future__ import annotations

import numpy as np


def _xy(x, y) -> tuple[np.ndarray, np.ndarray]:
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("x and y must be the same length")
    return x, y


def sse(x, y, slope: float, intercept: float) -> float:
    """Sum of squared errors (SSE): how far the line is from the points, in total."""
    x, y = _xy(x, y)
    return float(((slope * x + intercept - y) ** 2).sum())


def sse_curve(x, y, slopes=None, intercepts=None, *, slope=None, intercept=None) -> np.ndarray:
    """SSE as one setting changes and the other stays fixed.

    Pass ``slopes`` with a fixed ``intercept``, or ``intercepts`` with a fixed ``slope``.
    """
    if (slopes is None) == (intercepts is None):
        raise ValueError("Pass slopes or intercepts, not both or neither")
    if slopes is not None:
        return np.array([sse(x, y, a, intercept) for a in slopes])
    return np.array([sse(x, y, slope, b) for b in intercepts])


def sse_surface(x, y, slopes, intercepts) -> np.ndarray:
    """SSE for every pair of settings: ``[i, j]`` uses ``slopes[i]`` and ``intercepts[j]``."""
    x, y = _xy(x, y)
    slopes = np.asarray(slopes, dtype=float)[:, None, None]
    intercepts = np.asarray(intercepts, dtype=float)[None, :, None]
    return ((slopes * x + intercepts - y) ** 2).sum(axis=2)
