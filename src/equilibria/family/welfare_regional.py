"""The GTAP regional EV on the family arrays (no Pyomo model).

The same shadow system as :func:`equilibria.templates.gtap.welfare_regional.regional_ev`:
per region, the household rows of ``period`` (``eq_yc`` ... ``eq_xaa_hhd``) with the
prices ``pa`` / ``pg`` / ``psave`` at their ``ref`` levels, ``u`` at its ``period``
level, and ``regy`` plus the household split free. Solving that square system gives the
equivalent income; the EV is it minus ``regy`` of ``ref``.

The rows are the single-period recording (``backend.records``) evaluated over the levels
of ``mp`` (``post_solve.Levels``); every unknown and every reference price lives in the
evaluator's overrides, so ``mp`` is never written. The Newton is the Pyomo one (same
tolerance, iteration limit and halving line search), with each row differentiated only
with respect to its own free leaves (``post_solve._dual``).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from equilibria.family.post_solve import Levels, _body_upper, _dual, _records
from equilibria.family.recorder import Node
from equilibria.templates.gtap.welfare_regional import _EQS, _FREE, _PRICES

Leaf = tuple[str, int]


def _leaves(res: Any) -> set[Leaf]:
    out: set[Leaf] = set()
    for side in (res.lhs, res.rhs):
        if isinstance(side, Node):
            out |= set(side.var_leaves())
    return out


def _deriv(res: Any, lv: Levels, leaf: Leaf) -> float:
    d = _dual(res.lhs, lv, leaf)[1]
    if isinstance(res.rhs, Node):
        d = d - _dual(res.rhs, lv, leaf)[1]
    return float(d)


def _solve_shadow(
    rows: list[Any],
    cols: list[list[int]],
    free: list[Leaf],
    lv: Levels,
    tol: float = 1e-12,
    maxit: int = 50,
) -> None:
    """Newton on ``rows`` for the ``free`` leaves (their values in ``lv.override``).
    ``cols[i]`` are the positions in ``free`` of row ``i``'s own free leaves."""
    bodies = [_body_upper(res) for res in rows]

    def resid() -> np.ndarray:
        return np.array([body(lv) - upper for body, upper in bodies], dtype=float)

    f = resid()
    for _ in range(maxit):
        if np.max(np.abs(f)) < tol:
            return
        jac = np.zeros((len(rows), len(free)))
        for i, res in enumerate(rows):
            for j in cols[i]:
                jac[i, j] = _deriv(res, lv, free[j])
        step = np.linalg.solve(jac, -f)
        x0 = np.array([lv.override[k] for k in free])
        t = 1.0
        g = np.full_like(f, np.nan)
        while True:
            for k, x in zip(free, x0 + t * step, strict=True):
                lv.override[k] = float(x)
            try:
                g = resid()
                ok = np.all(np.isfinite(g)) and np.linalg.norm(g) < np.linalg.norm(f)
            except (ValueError, TypeError, ArithmeticError):
                ok = False
            if ok or t < 1e-6:
                break
            t /= 2
        f = g
    raise RuntimeError(
        f"shadow system of the EV did not converge: |F| = {np.max(np.abs(f)):.2e}"
    )


def family_regional_ev(
    model: Any, period: str = "shock", ref: str = "check", shadow: dict | None = None
) -> dict[str, float]:
    """EV of the regional household of ``period`` at ``ref`` prices, in ``regy`` units,
    for a solved :class:`~equilibria.family.gtap_periods.GTAPFamilyPeriodModel`.
    ``shadow``: as in :func:`~equilibria.templates.gtap.welfare_regional.regional_ev`."""
    mp, backend, state = model.mp, model.run.backend, model.run.state
    at_ref = Levels(mp, backend, state, ref)
    recs = {eq: _records(backend, eq) for eq in _EQS}
    out: dict[str, float] = {}
    for r in backend.sets["r"]:
        rows = [res for eq in _EQS for key, res in recs[eq].items() if key[0] == r]
        leaves = [_leaves(res) for res in rows]
        involved = sorted(set().union(*leaves))
        free = [k for k in involved if k[0] in _FREE]
        if len(free) != len(rows):
            raise ValueError(
                f"{r}: the household block is not square "
                f"({len(rows)} rows, {len(free)} vars)"
            )
        lv = Levels(mp, backend, state, period)
        for k in involved:
            if k[0] in _PRICES:
                lv.override[k] = at_ref(*k)
        for k in free:
            lv.override[k] = lv(*k)
        pos = {k: j for j, k in enumerate(free)}
        cols = [[pos[k] for k in lf if k in pos] for lf in leaves]
        _solve_shadow(rows, cols, free, lv)
        regy = ("regy", lv.flat("regy", (r,)))
        out[r] = lv.override[regy] - at_ref(*regy)
        if shadow is not None:
            for k in free:
                shadow.setdefault(k[0], {})[tuple(lv.key(*k))] = (
                    float(at_ref(*k)),
                    float(lv.override[k]),
                )
    return out


__all__ = ["family_regional_ev"]
