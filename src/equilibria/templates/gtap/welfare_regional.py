"""EV of the regional household with the GTAP definition (gtapv7.tab, section 11).

GTAP defines EV as the income that, with the pre-shock prices held fixed, reaches
the post-shock utility ``u``, minus the pre-shock income
(``EV(r) = INCOMEEV(r)/100 * yev(r)``, with the "shadow" system of the regional
household: CDE private consumption, government and saving with their distribution
parameters).

In levels it is the same household block of the model with other data: its own
rows of the period are taken (``eq_yc`` ... ``eq_u``), the prices
``pa``/``pg``/``psave`` move to those of the reference period, ``u`` stays at that
of the period, and the income ``regy`` and the household split are left free.
Solving that square system gives the equivalent income; EV is that income minus the
reference ``regy``. Using the model rows avoids copying by hand parameters that the
model carries folded in (betas, CDE).

The model is left as it was (values and fixings).
"""

from __future__ import annotations

from typing import Any

import numpy as np

# The regional household block: square (14 families of rows and of variables). With
# Cobb-Douglas utility eq_uh uses the household quantities (xaa[., hhd]): so demand
# (eq_xc) and its copy in xaa (eq_xaa_hhd) go in too; in CDE they change nothing.
_EQS = (
    "eq_yc", "eq_yg", "eq_rsav", "eq_phi", "eq_phip", "eq_uh", "eq_ug",
    "eq_us", "eq_u", "eq_xg_agg", "eq_zcons", "eq_xcshr", "eq_xc", "eq_xaa_hhd",
)  # fmt: skip
_FREE = (
    "regy", "yc", "yg", "rsav", "phi", "phip", "uh",
    "ug", "us", "xg_agg", "zcons", "xcshr", "xc", "xaa",
)  # fmt: skip
_PRICES = ("pa", "pg", "psave")


def _rows(m: Any, r: str, period: str) -> list:
    rows = []
    for name in _EQS:
        comp = getattr(m, name)
        for idx in comp:
            key = idx if isinstance(idx, tuple) else (idx,)
            if key[0] == r and key[-1] == period:
                rows.append(comp[idx])
    return rows


def _solve_shadow(rows: list, free: list, tol: float = 1e-12, maxit: int = 50) -> None:
    from pyomo.core.expr.calculus.derivatives import Modes, differentiate
    from pyomo.environ import value

    def resid() -> np.ndarray:
        return np.array([value(c.body) - value(c.upper) for c in rows])

    f = resid()
    for _ in range(maxit):
        if np.max(np.abs(f)) < tol:
            return
        jac = np.array(
            [
                differentiate(c.body, wrt_list=free, mode=Modes.reverse_numeric)
                for c in rows
            ]
        )
        step = np.linalg.solve(jac, -f)
        x0 = np.array([v.value for v in free])
        t = 1.0
        while True:
            for v, x in zip(free, x0 + t * step, strict=True):
                v.set_value(float(x), skip_validation=True)
            try:
                g = resid()
                ok = np.all(np.isfinite(g)) and np.linalg.norm(g) < np.linalg.norm(f)
            except (ValueError, ArithmeticError):
                ok = False
            if ok or t < 1e-6:
                break
            t /= 2
        f = g
    raise RuntimeError(
        f"EV shadow system did not converge: |F| = {np.max(np.abs(f)):.2e}"
    )


def regional_ev(
    m: Any, period: str = "shock", ref: str = "check", shadow: dict | None = None
) -> dict[str, float]:
    """Regional household EV of ``period`` at ``ref`` prices, in units of ``regy``.

    ``shadow``: a dict that receives the shadow system's solution,
    ``shadow[var][index] = (level at ref, shadow level)`` for every unknown of
    ``_FREE`` (index without the period): GEMPACK's EV variables (``yev`` = ``regy``,
    ``ypev`` = ``yc``, ``qpev`` = ``xaa`` of ``hhd``...)."""
    from pyomo.core.expr.visitor import identify_variables
    from pyomo.environ import value

    out: dict[str, float] = {}
    for r in m.r:
        rows = _rows(m, r, period)
        involved = {id(v): v for c in rows for v in identify_variables(c.body)}.values()
        free = [v for v in involved if v.parent_component().local_name in _FREE]
        prices = [v for v in involved if v.parent_component().local_name in _PRICES]
        if len(free) != len(rows):
            raise ValueError(
                f"{r}: the household block is not square "
                f"({len(rows)} rows, {len(free)} vars)"
            )
        saved = {id(v): (v, v.value, v.fixed) for v in [*free, *prices, m.u[r, period]]}
        try:
            for v in prices:
                idx = v.index()
                v.fix(value(v.parent_component()[(*idx[:-1], ref)]))
            m.u[r, period].fix()
            for v in free:
                v.unfix()
            _solve_shadow(rows, free)
            out[r] = value(m.regy[r, period]) - value(m.regy[r, ref])
            if shadow is not None:
                for v in free:
                    comp, idx = v.parent_component(), v.index()
                    idx = idx if isinstance(idx, tuple) else (idx,)
                    at_ref = value(comp[(*idx[:-1], ref)])
                    shadow.setdefault(comp.local_name, {})[idx[:-1]] = (
                        at_ref,
                        value(v),
                    )
        finally:
            for v, val, fixed in saved.values():
                v.set_value(val, skip_validation=True)
                if fixed:
                    v.fix()
                else:
                    v.unfix()
    return out
