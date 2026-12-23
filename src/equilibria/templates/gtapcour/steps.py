"""GTAPCOUR's shock step: the shock walked as GEMSIM walks it.

GEMSIM moves a shocked variable by equal amounts of its level in each step:
step k of K puts it at ``start (1 + (k/K) pct/100)``, not at the equal-ratio
point ``start (1 + pct/100)^(k/K)`` gtap6 uses. The end point is the same, so
no levels variable moves; what moves is every report summed along the path
(the Divisia indices and the ``(linear,change)`` welfare decomposition).
Measured on ftenfenr (K = 8/16 with Richardson): CNTqimisr(lmn,EU,MOR) is
20.4757 on the equal-ratio path, 20.7713 on the equal-amount path and 20.7713
in GEMSIM, whose RunGTAP twin agrees with it to 6e-6 (design, "Shock path").
"""

from __future__ import annotations

from collections.abc import Mapping

from equilibria.core.recipe import StepContext
from equilibria.templates.gtap6.steps import path_periods


def apply_shock_levels(ctx: StepContext) -> None:
    """Set the shock of ``ctx.period``, step k of K, on GEMSIM's path: each
    shocked cell at ``start (1 + (k/K) pct/100)`` (``ctx.shock``: levels cell
    -> ``{index: GEMPACK pct}``). Raises on a cell the closure does not fix
    and on a shock that changes nothing."""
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
        level = m.value(name, key, start) * (1.0 + (k / n) * pct / 100.0)
        m.fix(name, key, period, level)
