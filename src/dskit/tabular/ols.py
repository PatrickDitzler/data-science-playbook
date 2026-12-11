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
        raise ValueError(
            f"x has {x.size} values and y has {y.size}, so they cannot be paired. "
            "Pass one y value for each x value."
        )
    return x, y


def sse(x, y, slope: float, intercept: float) -> float:
    """Return the sum of squared errors (SSE): how far the line is from the points, in total."""
    x, y = _xy(x, y)
    return float(((slope * x + intercept - y) ** 2).sum())


def sse_curve(x, y, slopes=None, intercepts=None, *, slope=None, intercept=None) -> np.ndarray:
    """Return the SSE as one setting changes and the other stays fixed.

    Pass ``slopes`` with a fixed ``intercept``, or ``intercepts`` with a fixed ``slope``.
    """
    if (slopes is None) == (intercepts is None):
        raise ValueError(
            "Got both slopes and intercepts, or neither, so it is unclear which to vary. "
            "Pass one of them, with the other setting fixed."
        )
    fixed, fixed_name = (intercept, "intercept") if slopes is not None else (slope, "slope")
    if fixed is None:
        raise ValueError(
            f"No {fixed_name} was given, so there is no fixed setting to hold. "
            f"Pass {fixed_name}= as a number."
        )
    if slopes is not None:
        return np.array([sse(x, y, candidate, intercept) for candidate in slopes])
    return np.array([sse(x, y, slope, candidate) for candidate in intercepts])


def sse_surface(x, y, slopes, intercepts) -> np.ndarray:
    """Return the SSE for every pair: ``[i, j]`` uses ``slopes[i]`` and ``intercepts[j]``."""
    x, y = _xy(x, y)
    slopes = np.asarray(slopes, dtype=float)[:, None, None]
    intercepts = np.asarray(intercepts, dtype=float)[None, :, None]
    return ((slopes * x + intercepts - y) ** 2).sum(axis=2)
