"""SIMPLE's own steps: set a run's shock (GEMPACK percentages) in the levels."""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from equilibria.core.recipe import StepContext

_log = logging.getLogger(__name__)


def apply_shock(ctx: StepContext) -> None:
    """Set the exercise's shock in ``ctx.period`` from the prior period's levels.

    ``ctx.shock`` maps a levels instrument (``AFAC``, ``PFIMP``, ``FTOT``...;
    ``levels_shock`` turns a cmf's shocks into this) to ``{index: pct}``, or to
    one ``pct`` for every cell; ``pct`` is a GEMPACK percentage, so the new
    level is ``prior * (1 + pct/100)``. Raises on a shock to a cell the model
    does not fix (an endogenous cell, as GEMSIM does), and on a shock that
    changes nothing (no cell, or every percentage 0): a run is a shock.
    """
    m, period = ctx.model, ctx.period.name
    if ctx.prior is None:
        raise ValueError(f"shock in {period!r}: no prior period to shock from")
    prior = ctx.prior.name
    exo = m.exogenous()
    post = sorted(set(ctx.shock) & POST_SOLVE)
    if post:
        raise ValueError(f"shock on {post}: computed after the solve, not a shock")
    targets: dict[tuple[str, tuple], float] = {}
    for name, pcts in ctx.shock.items():
        cells = {key for n, key in exo if n == name}
        if not cells:
            raise ValueError(
                f"shock on {name!r}: not fixed in this model's closure (endogenous)"
            )
        if isinstance(pcts, Mapping):
            for key, pct in pcts.items():
                k = key if isinstance(key, tuple) else (key,)
                if k not in cells:
                    raise ValueError(
                        f"shock on {name}{k}: not fixed in this closure (endogenous)"
                    )
                targets[(name, k)] = float(pct)
        else:
            targets.update({(name, k): float(pcts) for k in cells})
    if not any(targets.values()):
        raise ValueError(f"shock in {period!r} changes nothing: {dict(ctx.shock)}")
    _ffac_uniform(m, period, targets)
    for (name, key), pct in targets.items():
        m.fix(name, key, period, m.value(name, key, prior) * (1.0 + pct / 100.0))


def _ffac_uniform(m: Any, period: str, targets: dict) -> None:
    """A FFAC shock must be one percentage over every industry of a factor:
    ``XFAC_I(f) = sum_i XT(f,i)`` (design Decision 6) is exact only while
    every industry pays one price for a factor."""
    inds = {k[1] for k in m.values("FFAC", period)}
    by_factor: dict[str, dict[str, float]] = {}
    for (name, (f, i)), pct in ((k, v) for k, v in targets.items() if k[0] == "FFAC"):
        by_factor.setdefault(f, {})[i] = pct
    for f, pcts in by_factor.items():
        if set(pcts) != inds or len(set(pcts.values())) != 1:
            raise ValueError(
                f"shock on FFAC({f}, ...): must be uniform over IND (one "
                "percentage for every industry); XFAC_I is the plain sum of XT, "
                "exact only with one factor price across industries (Decision 6)"
            )


# variables a step computes after the solve: no row, never shocked
POST_SOLVE: frozenset[str] = frozenset({"XGDP"})


def shocked_cells(ctx: StepContext) -> dict[tuple[str, tuple], tuple[float, float]]:
    """``{(name, index): (prior level, level)}`` of every fixed cell the
    period changes from its prior."""
    m, period = ctx.model, ctx.period.name
    assert ctx.prior is not None
    out = {}
    for name, key in m.exogenous():
        a, b = m.value(name, key, ctx.prior.name), m.value(name, key, period)
        if a != b:
            out[(name, key)] = (a, b)
    return out


def solve_along(
    ctx: StepContext, points: int, record: Callable[[float], None]
) -> list[str]:
    """Solve the period at ``t = (points-1)/points, ..., 1/points`` of its
    shock (each shocked cell at ``prior * (level/prior)**t``, the equal-ratio
    path GEMSIM's steps follow), each from the one before, calling
    ``record(t)`` after each solve; then put the period back at its own
    solution (``t = 1``). Returns the solver codes."""
    m, period = ctx.model, ctx.period.name
    solver = ctx.recipe.plan(ctx.period).solver
    assert solver is not None
    cells = shocked_cells(ctx)
    saved = {name: m.values(name, period) for name in m.var_names()}
    codes = []
    try:
        for k in range(points - 1, 0, -1):
            t = k / points
            for (name, key), (a, b) in cells.items():
                m.fix(name, key, period, a * (b / a) ** t)
            codes.append(solver(m))
            record(t)
    finally:
        for name, levels in saved.items():
            m.set_values(name, period, levels)
        for (name, key), (_, b) in cells.items():
            m.fix(name, key, period, b)
    return codes


def divisia_xgdp(points: int = 32) -> Callable[[StepContext], None]:
    """``XGDP`` in the period: E_xgdp's Divisia index of effective factor
    inputs ``XT(f,i)*LAM(f,i)`` (``xfac - afac``) with current value weights
    ``PT*XT/sum PT*XT`` (``FACTOR/VGDP``), chained (Tornqvist: the mean of the
    two ends' weights) over ``points`` equal-ratio steps of the shock, from
    the prior period (design Decision 1). Cells with no factor (base 0) have
    no weight. Raises if a point along the path does not solve."""

    def step(ctx: StepContext) -> None:
        m, period = ctx.model, ctx.period.name
        if ctx.prior is None:
            raise ValueError(f"xgdp in {period!r}: no prior period to chain from")
        if ctx.status != "optimal":
            # no point to chain from: XGDP is NaN, so a comparison raises
            _log.warning("xgdp in %s: the shock solve gave %r; XGDP set to NaN",
                         period, ctx.status)  # fmt: skip
            m.fix("XGDP", (), period, float("nan"))
            return
        prior = ctx.prior.name
        # the factor cells (f, i): AFAC's index, with a factor in the data
        cells = [k for k in m.values("AFAC", "base") if m.value("XT", k, "base")]

        def state(p: str) -> tuple[np.ndarray, np.ndarray]:
            xt, pt, lam = m.values("XT", p), m.values("PT", p), m.values("LAM", p)
            q = np.array([xt[c] * lam[c] for c in cells])
            v = np.array([pt[c] * xt[c] for c in cells])
            return q, v / v.sum()

        states = [state(period)]  # t = 1, then down to t = 1/points
        codes = solve_along(ctx, points, lambda _t: states.append(state(period)))
        bad = [c for c in codes if c != "optimal"]
        if bad:
            raise RuntimeError(f"xgdp: {len(bad)} of {len(codes)} path points failed")
        states.append(state(prior))  # t = 0
        states.reverse()
        log_index = sum(
            float(0.5 * (w0 + w1) @ np.log(q1 / q0))
            for (q0, w0), (q1, w1) in zip(states[:-1], states[1:], strict=True)
        )
        m.fix("XGDP", (), period, m.value("XGDP", (), prior) * float(np.exp(log_index)))

    step.__name__ = "divisia_xgdp"
    return step
