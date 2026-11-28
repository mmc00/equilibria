"""GAMS intrinsic functions MANAGE's equations use, with GAMS's definitions.

Two forms of each: a float one (``ncp_vu_pow``, ``sigmoid``: the CONVERT rows,
``convert.py``) and a Pyomo one (``ncp_vu_pow_expr``, ``sigmoid_expr``: the
blocks' rows). Both share the formulas below and match GAMS 53 on the recorded
grid (``data/manage/manage_intrinsics/``, ``reference("manage_intrinsics", "gams")``)
to 1e-15; ``tests/templates/manage/test_intrinsics.py`` checks it.

- ``ncpVUpow(r, s, mu)``, the Veelken-Ulbrich smoothed ``min(r, s)``: with
  ``t = r - s``, ``min(r, s)`` where ``|t| >= mu`` (GAMS returns it exactly:
  ``(r + s - |t|)/2`` would differ from it by an ulp), and
  ``(r + s - mu/8*(-(t/mu)**4 + 6*(t/mu)**2 + 3))/2`` inside the band,
  computed as ``s + (t - ...)/2``, which rounds as GAMS does at 17 (the
  plain form is an ulp off there; the grid's ``v64``). The
  polynomial meets ``|t|`` at ``|t| = mu`` with its first and second
  derivatives, so the function is twice differentiable.
- ``sigmoid(x) = 1/(1 + exp(-x))``, written ``exp(x)/(1 + exp(x))`` for
  ``x < 0`` (the same function, no overflow), and exactly 0 below
  ``-ln(1e250)``, where GAMS returns 0 (measured on the grid: 0 at -575.64628,
  1.00007e-250 at -575.6462).
"""

from __future__ import annotations

import math
import numbers
from typing import Any

import numpy as np
import pyomo.environ as pyo

# Below this GAMS's sigmoid is exactly 0 (the grid: -ln(1e250)).
SIGMOID_ZERO = -250 * math.log(10)


def _vu_band(r: Any, s: Any, mu: float) -> Any:
    """``ncpVUpow`` inside the band ``|r - s| < mu``: plain arithmetic, so it
    builds a float or a Pyomo expression."""
    t = r - s
    z = t / mu
    # (r + s - f(t))/2 written from s: GAMS's value to the ulp (the grid)
    return s + (t - mu / 8 * (-(z**4) + 6 * z**2 + 3)) / 2


def ncp_vu_pow(r: float, s: float, mu: float = 0.0) -> float:
    """GAMS ``ncpVUpow(r, s, mu)`` on floats."""
    t = r - s
    if abs(t) >= mu:
        return min(r, s)
    return _vu_band(r, s, mu)


def ncp_vu_pow_expr(r: Any, s: Any, mu: Any = 0.0) -> Any:
    """GAMS ``ncpVUpow(r, s, mu)`` as a Pyomo expression of ``r`` and ``s``.

    Three branches in an ``Expr_if``: ``s`` where ``r - s >= mu``, ``r`` where
    ``r - s <= -mu``, the band polynomial between. They join with equal value,
    slope and curvature, so a Newton solver sees a C2 function; ``mu`` is a
    number (the smoothing constant of the equation), and with ``mu = 0`` the
    band is empty and the function is ``min(r, s)``. ``mu`` may also be a
    positive Pyomo expression of fixed cells (``e_interest`` smooths by last
    year's government income, model.inc:2079).
    """
    if isinstance(mu, numbers.Real) or (isinstance(mu, np.ndarray) and mu.ndim == 0):
        mu = float(mu)
        if mu < 0:
            raise ValueError(f"ncpVUpow: mu = {mu} must not be negative")
        if mu == 0:
            return pyo.Expr_if(IF=r - s >= 0, THEN=s, ELSE=r)
    return pyo.Expr_if(
        IF=r - s >= mu,
        THEN=s,
        ELSE=pyo.Expr_if(IF=r - s <= -mu, THEN=r, ELSE=_vu_band(r, s, mu)),
    )


def sigmoid(x: float) -> float:
    """GAMS ``sigmoid(x)`` on floats."""
    if x < SIGMOID_ZERO:
        return 0.0
    if x < 0:
        e = math.exp(x)
        return e / (1 + e)
    return 1.0 / (1.0 + math.exp(-x))


def sigmoid_expr(x: Any) -> Any:
    """GAMS ``sigmoid(x)`` as a Pyomo expression of ``x``.

    Pyomo evaluates every branch of an ``Expr_if``, so ``exp`` only ever sees
    ``-|x|`` (``u``, itself an ``Expr_if`` so that its slope at 0 is the
    branch's, not ``abs``'s): ``1/(1 + exp(-u))`` for ``x >= 0`` and
    ``exp(-u)/(1 + exp(-u))`` below, the same function on both sides, so the
    branch adds no kink. The cut to 0 below ``SIGMOID_ZERO`` is GAMS's (a jump
    of 1e-250)."""
    u = pyo.Expr_if(IF=x >= 0, THEN=x, ELSE=-x)
    e = pyo.exp(-u)
    return pyo.Expr_if(
        IF=x >= 0,
        THEN=1 / (1 + e),
        ELSE=pyo.Expr_if(IF=x < SIGMOID_ZERO, THEN=0.0, ELSE=e / (1 + e)),
    )
