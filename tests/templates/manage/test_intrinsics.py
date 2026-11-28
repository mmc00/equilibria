"""GAMS's ``ncpVUpow`` and ``sigmoid`` in Python, float and Pyomo forms, against
GAMS 53 on a grid (``data/manage/manage_intrinsics/``: ``grid.gms`` and its recorded
``grid.gdx``).

The grid crosses the smoothing band of ``ncpVUpow`` (``|r - s| < mu``), sits on
its edge, has ``mu = 0`` and the arguments ``e_xfmSup`` passes it
(model.inc:2775); ``sigmoid`` runs from -1000 to 1000, through the point below
which GAMS returns 0 (``-ln(1e250)``)."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pyomo.environ as pyo
import pytest

from equilibria.babel.gdx.reader import read_gdx, read_parameter_values
from equilibria.sources import reference
from equilibria.templates.manage.intrinsics import (
    ncp_vu_pow,
    ncp_vu_pow_expr,
    sigmoid,
    sigmoid_expr,
)

TOL = 1e-15


@pytest.fixture(scope="module")
def grid() -> dict[str, Mapping[tuple[str, ...], float]]:
    gdx = read_gdx(reference("manage_intrinsics", "gams") / "grid.gdx")
    return {n: read_parameter_values(gdx, n) for n in ("r", "s", "mu", "vu", "x", "sg")}


def _var(m: pyo.ConcreteModel, name: str, value: float) -> pyo.Var:
    v = pyo.Var(initialize=value)
    m.add_component(name, v)
    return v


def test_intrinsics_match_gams(grid) -> None:  # noqa: ANN001
    r, s, mu, vu, x, sg = (grid[n] for n in ("r", "s", "mu", "vu", "x", "sg"))
    assert len(vu) == 64 and len(sg) == 147
    m = pyo.ConcreteModel()
    worst = {"vu float": 0.0, "vu pyomo": 0.0, "sg float": 0.0, "sg pyomo": 0.0}
    inside = 0
    for n, key in enumerate(sorted(vu)):
        ri, si, mi = r.get(key, 0.0), s.get(key, 0.0), mu.get(key, 0.0)
        inside += abs(ri - si) < mi
        rv, sv = _var(m, f"r{n}", ri), _var(m, f"s{n}", si)
        for what, got in (
            ("vu float", ncp_vu_pow(ri, si, mi)),
            ("vu pyomo", pyo.value(ncp_vu_pow_expr(rv, sv, mi))),
        ):
            worst[what] = max(worst[what], abs(got - vu[key]))
    for n, key in enumerate(sorted(sg)):
        xi = x.get(key, 0.0)
        xv = _var(m, f"x{n}", xi)
        for what, got in (
            ("sg float", sigmoid(xi)),
            ("sg pyomo", pyo.value(sigmoid_expr(xv))),
        ):
            worst[what] = max(worst[what], abs(got - sg[key]))
    assert inside >= 20  # the band is crossed, not only its outside
    assert all(w <= TOL for w in worst.values()), worst


def test_sigmoid_turns_to_zero_where_gams_does(grid) -> None:  # noqa: ANN001
    """GAMS returns exactly 0 below -ln(1e250) and the tiny value above it."""
    x, sg = grid["x"], grid["sg"]
    m = pyo.ConcreteModel()
    for n, key in enumerate(sorted(sg)):
        xi = x.get(key, 0.0)
        if not -600 <= xi <= -575:
            continue
        expr = pyo.value(sigmoid_expr(_var(m, f"x{n}", xi)))
        assert (sigmoid(xi) == 0) == (sg[key] == 0) == (expr == 0), xi


def test_ncp_vu_pow_expr_is_a_pyomo_expression_with_three_branches() -> None:
    """Outside the band ``min(r, s)``, inside it GAMS's polynomial: the form a
    solver sees is an ``Expr_if``, not a float evaluated once."""
    m = pyo.ConcreteModel()
    r, s = _var(m, "r", 1.0), _var(m, "s", 1.0 + 0.3e-7)
    expr = ncp_vu_pow_expr(r, s, 1e-7)
    assert not isinstance(expr, float)
    inside = pyo.value(expr)
    s.set_value(1.0 + 3e-7)
    assert pyo.value(expr) == 1.0  # t <= -mu: r
    r.set_value(2.0)
    assert pyo.value(expr) == 1.0 + 3e-7  # t >= mu: s
    assert inside == pytest.approx(ncp_vu_pow(1.0, 1.0 + 0.3e-7, 1e-7), abs=1e-16)


def test_ncp_vu_pow_expr_checks_a_numpy_mu() -> None:
    """A numpy scalar or 0-d array is a number: ``mu < 0`` still raises."""
    m = pyo.ConcreteModel()
    r, s = _var(m, "r", 1.0), _var(m, "s", 2.0)
    for mu in (np.float64(-1e-7), np.array(-1e-7), np.int64(-1)):
        with pytest.raises(ValueError, match="negative"):
            ncp_vu_pow_expr(r, s, mu)
