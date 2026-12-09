"""GTAP 6.2's own steps: walk a run's shock along K step periods, and carry
the Divisia rows' levels and weights from one period to the next."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from equilibria.core.recipe import StepContext
from equilibria.templates.gtap6.blocks import CARRY, carry_values


def path_periods(ctx: StepContext) -> tuple[str, list[str]]:
    """The period the shock starts from (the one before the first ``shock``
    period) and the shock periods in order."""
    names = [p.name for p in ctx.recipe.periods if p.kind == "shock"]
    first = next(p for p in ctx.recipe.periods if p.kind == "shock")
    start = ctx.recipe.prior(first)
    if start is None:
        raise ValueError("the shock needs a period before it (check)")
    return start.name, names


def apply_shock_path(ctx: StepContext) -> None:
    """Set the shock of ``ctx.period``, step k of K, on the equal-ratio path
    from the start period: each shocked cell at
    ``start * (1 + pct/100)^(k/K)`` (``ctx.shock``: levels cell ->
    ``{index: GEMPACK pct}``). Raises on a cell the closure does not fix and
    on a shock that changes nothing."""
    m, period = ctx.model, ctx.period.name
    start, names = path_periods(ctx)
    k, n = names.index(period) + 1, len(names)
    exo = m.exogenous()
    targets: dict[tuple[str, tuple], float] = {}
    for name, pcts in ctx.shock.items():
        if not isinstance(pcts, Mapping):
            raise ValueError(f"shock on {name}: give {{index: pct}}")
        for key, pct in pcts.items():
            k_ = key if isinstance(key, tuple) else (key,)
            if (name, k_) not in exo:
                raise ValueError(
                    f"shock on {name}{k_}: not fixed in this closure (endogenous)"
                )
            targets[(name, k_)] = float(pct)
    if not any(targets.values()):
        raise ValueError(f"shock in {period!r} changes nothing: {dict(ctx.shock)}")
    for (name, key), pct in targets.items():
        level = m.value(name, key, start) * (1.0 + pct / 100.0) ** (k / n)
        m.fix(name, key, period, level)


# extrapolation weights from the 1, 2 or 3 path periods before a step
_EXTRAPOLATE: dict[int, tuple[float, ...]] = {1: (1.0,), 2: (2.0, -1.0),
                                              3: (3.0, -3.0, 1.0)}  # fmt: skip


def extrapolate_from_priors(ctx: StepContext) -> None:
    """Start ``ctx.period`` from the polynomial through the path periods before
    it (the start period, then the steps): ``2 x1 - x2`` from two,
    ``3 x1 - 3 x2 + x3`` from three or more (``x1`` the prior). Exogenous cells
    and the Divisia carry (``CARRY``, written by ``divisia_carry``) keep theirs;
    the first step keeps the prior's levels (``seed_from_prior``). Run it after
    ``seed_from_prior`` (change gtapcour-hermite-path: a node starts 2 or 3
    Newton iterations from its solution)."""
    m, period = ctx.model, ctx.period.name
    start, names = path_periods(ctx)
    path = [start, *names]
    priors = path[: path.index(period)][::-1][:3]
    if len(priors) < 2:
        return
    weights = _EXTRAPOLATE[len(priors)]
    exo: dict[str, set] = {}
    for name, index in m.exogenous():
        exo.setdefault(name, set()).add(index)
    for name in m.var_names():
        if name in CARRY:
            continue
        rows = [m.values(name, p) for p in priors]
        fixed = exo.get(name, set())
        m.set_values(name, period, {
            k: sum(w * r[k] for w, r in zip(weights, rows, strict=True))
            for k in rows[0] if k not in fixed
        })  # fmt: skip


def divisia_carry(ctx: StepContext) -> None:
    """Write the prior period's levels and Divisia weights into the carry
    cells of ``ctx.period`` (``DivisiaRows``). In a Fisher recipe (one shock
    period) the prior is ``check``, so the rows run from check to the shock."""
    if ctx.prior is None:
        return
    m, period, prior = ctx.model, ctx.period.name, ctx.prior.name
    sets = ctx.template.calibration().sets
    delta = np.asarray(ctx.template.calibration().values["delta"], dtype=float)

    def get(name: str, index: tuple) -> float:
        return m.value(name, index, prior)

    for name, cells in carry_values(get, sets["REG"], sets["TRAD"], sets["ENDW"],
                                    delta).items():  # fmt: skip
        for index, value in cells.items():
            m.fix(name, index, period, value)


def solved(ctx: StepContext) -> None:
    """Raise if the period did not solve: a path step that fails leaves the
    next step nothing to start from."""
    if ctx.status != "optimal":
        raise RuntimeError(f"period {ctx.period.name}: the solve gave {ctx.status!r}")


__all__ = ["apply_shock_path", "divisia_carry", "extrapolate_from_priors", "solved"]
_ = Any
