"""The Hermite path's pieces that need no solve (change gtapcour-hermite-path):
the derivatives from the nodes and the Romberg combination."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.templates.gtap6.hermite import _romberg, node_derivatives
from equilibria.templates.gtap6.reports import State


def _path(n: int, f) -> list[State]:
    t = np.linspace(0.0, 1.0, n + 1)
    return [State({"x": np.array([f(tk), 2 * f(tk)]), "s": f(tk), "tag": "keep"})
            for tk in t]  # fmt: skip


def test_derivatives_exact_on_a_quartic() -> None:
    """Five-point differences, central and one-sided, are exact up to degree 4."""

    def f(t):
        return 1 + 2 * t - 3 * t**2 + 0.5 * t**3 + 4 * t**4

    def df(t):
        return 2 - 6 * t + 1.5 * t**2 + 16 * t**3

    d = node_derivatives(_path(8, f))
    for k, tk in enumerate(np.linspace(0.0, 1.0, 9)):
        np.testing.assert_allclose(d[k]["x"], [df(tk), 2 * df(tk)], rtol=1e-11)
        assert d[k]["s"] == pytest.approx(df(tk), rel=1e-11, abs=1e-11)
        assert "tag" not in d[k]


def test_fewer_than_five_intervals_raise() -> None:
    with pytest.raises(ValueError, match="needs 5 intervals"):
        node_derivatives(_path(4, lambda t: t))


def test_romberg_exact_on_a_quintic_integral() -> None:
    """Trapezoids at h, 2h, 4h combined by Romberg integrate t^5 exactly."""

    def trap(n: int) -> float:
        t = np.linspace(0.0, 1.0, n + 1)
        y = t**5
        return float((y[1:] + y[:-1]).sum() / (2 * n))

    assert _romberg(trap(16), trap(8), trap(4)) == pytest.approx(1 / 6, rel=1e-13)
