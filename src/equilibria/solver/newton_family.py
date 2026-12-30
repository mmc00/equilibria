"""A recipe solver for ``GenericFamilyPeriodModel``: Newton on one period's rows.

The period is the one whose rows are active (``freeze_other_periods`` leaves one).
Its free cells are the columns and its active rows the equations; the system must
be square. No closure, matching table or environment tuning: those are GTAP's
(``newton_gtap``). The step is ``newton_tr`` with a direct sparse solve and the
numeric column matching it does when given no permutation.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

# a residual of this many units in the last place of the largest level is rounding
ROUNDING = 16


def _active_period(model: Any) -> str:
    periods = {t for r in model.mp.rows.values() for t in np.unique(r.period[r.active])}
    if len(periods) != 1:
        raise ValueError(f"expected rows active in one period, got {sorted(periods)}")
    return periods.pop()


def newton_family(
    *,
    tol: float = 1e-10,
    maxit: int = 50,
    delta: float | None = None,
    stall: int | None = None,
    scaled: bool = False,
    damped: bool = True,
) -> Callable[[Any], str]:
    """Solve the active period to ``||F||_inf < tol``; ``"optimal"`` or ``"failed"``.

    ``delta``: ``newton_tr``'s trust radius. Its default fits levels near 1; a model
    whose levels are of the order of 1e5 needs one of that order. ``stall``: stop
    after this many iterations without a fall of ``||F||_inf``; the point is then
    ``"optimal"`` too when the residual is at the rounding of its largest level
    (``ROUNDING`` ulps), since no step can lower it: at 2e5 an ulp is 3e-11, and a row
    of a few terms cannot be told from 0 below 1e-10. ``scaled``: measure each column
    by its start level and each row by its largest term there (1 at least), so a model
    with prices near 1 and levels of 1e5 does not refuse a good step for the rounding
    of its large rows; ``tol`` stays on the rows as written. ``damped=False``: whole
    Newton steps with no trust region, at most ``maxit``, for a start near the solution
    where a few badly scaled rows make the residual rise before it falls, which a trust
    region answers with tiny steps. It can end at another solution: check the point."""

    def solve(model: Any) -> str:
        from scipy.sparse import diags_array

        from equilibria.solver.newton_tr import newton_tr

        period = _active_period(model)
        ps = model.period_system(period)
        rows = np.flatnonzero(ps.active)
        n_cols = ps.layout.n_cols
        if rows.size != n_cols:
            raise ValueError(
                f"not square: {rows.size} rows, {n_cols} free cells in {period}"
            )
        lb, ub = np.full(n_cols, -np.inf), np.full(n_cols, np.inf)
        for name, (slots, at) in ps.cols.items():
            lb[slots] = model.mp.vars[name].lb[at]
            ub[slots] = model.mp.vars[name].ub[at]

        x0 = ps.x0()
        col, row = np.ones(n_cols), np.ones(n_cols)
        if scaled:
            col = np.maximum(np.abs(x0), 1.0)
            terms = abs(ps.system.jac(x0).tocsr()[rows]).multiply(col).tocsr()
            row = np.maximum(terms.max(axis=1).toarray().ravel(), 1.0)
        by_row = diags_array(1 / row)

        def F(y: np.ndarray) -> np.ndarray:
            return ps.system.F(y * col)[rows] / row

        def J(y: np.ndarray) -> Any:
            j = ps.system.jac(y * col).tocsr()[rows]
            return (by_row @ j.multiply(col)).tocsr() if scaled else j

        if not damped:
            return _whole_steps(model, ps, F, J, x0, col, row, tol, maxit)

        res = newton_tr(
            F,
            J,
            x0 / col,
            lb / col,
            ub / col,
            ftol=0.0 if scaled else tol,
            fscale=1 / row if scaled else None,
            reltol=tol if scaled else None,
            linsolve="direct",
            maxit=maxit,
            delta=delta,
            stall=stall,
        )
        x = res.x * col
        model.write_back(ps, x)
        residual = float(np.max(np.abs(F(res.x) * row))) if rows.size else 0.0
        solved = res.success and residual < tol
        if res.stalled and n_cols:
            solved = residual <= ROUNDING * float(np.spacing(np.max(np.abs(x))))
        code = "optimal" if solved else "failed"
        model.last_solve = {"code": code, "residual": residual, "iterations": res.nit}
        return code

    return solve


def _whole_steps(
    model: Any,
    ps: Any,
    F: Callable[[np.ndarray], np.ndarray],
    J: Callable[[np.ndarray], Any],
    x0: np.ndarray,
    col: np.ndarray,
    row: np.ndarray,
    tol: float,
    maxit: int,
) -> str:
    """Undamped Newton on the scaled system; a failure leaves the start as it was."""
    from scipy.sparse.linalg import splu

    y, residual, solved, n = x0 / col, np.inf, False, 0
    with np.errstate(all="ignore"):
        for n in range(maxit + 1):
            f, last = F(y), residual
            residual = float(np.max(np.abs(f * row))) if f.size else 0.0
            if not np.isfinite(residual):
                break
            floor = ROUNDING * float(np.spacing(np.max(np.abs(y * col), initial=1.0)))
            # below ``tol``, or at the rounding of the largest level and no longer falling
            solved = residual < tol or (residual <= floor and residual >= last / 2)
            if solved or n == maxit:
                break
            try:
                y = y - splu(J(y).tocsc()).solve(f)
            except RuntimeError:  # singular
                break
    if solved:
        model.write_back(ps, y * col)
    code = "optimal" if solved else "failed"
    model.last_solve = {"code": code, "residual": residual, "iterations": n}
    return code
