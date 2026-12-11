from __future__ import annotations

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from dskit.data import synthetic
from dskit.tabular import ols


@pytest.fixture
def cars():
    return synthetic.make("mpg", n=200).dropna()


@pytest.fixture
def reference(cars):
    return LinearRegression().fit(cars[["weight"]], cars["mpg"])


def test_sse_is_minimized_at_least_squares(cars, reference):
    x, y = cars["weight"], cars["mpg"]
    slope, intercept = reference.coef_[0], reference.intercept_
    best = ols.sse(x, y, slope, intercept)
    assert np.isclose(best, ((reference.predict(cars[["weight"]]) - y) ** 2).sum())
    slopes = np.linspace(slope - 0.001, slope + 0.001, 21)
    intercepts = np.linspace(intercept - 2, intercept + 2, 21)

    # Both grids are centered on the best fit, so the minimum sits in the middle (index 10)
    by_slope = ols.sse_curve(x, y, slopes, intercept=intercept)
    by_intercept = ols.sse_curve(x, y, intercepts=intercepts, slope=slope)
    assert by_slope.argmin() == 10 and by_intercept.argmin() == 10
    surface = ols.sse_surface(x, y, slopes, intercepts)
    assert surface.shape == (21, 21)
    assert np.unravel_index(surface.argmin(), surface.shape) == (10, 10)
    assert np.isclose(surface[3, 7], ols.sse(x, y, slopes[3], intercepts[7]))
    with pytest.raises(ValueError):
        ols.sse_curve(x, y)


def test_sse_curve_needs_the_fixed_setting(cars):
    x, y = cars["weight"], cars["mpg"]
    with pytest.raises(ValueError, match="intercept"):
        ols.sse_curve(x, y, slopes=[0.5, 1.0])
    with pytest.raises(ValueError, match="slope"):
        ols.sse_curve(x, y, intercepts=[0.5, 1.0])
