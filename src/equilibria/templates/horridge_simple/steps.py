"""SIMPLE's own steps: set a run's shock (GEMPACK percentages) in the levels."""

from __future__ import annotations

from collections.abc import Mapping

from equilibria.core.recipe import StepContext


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
    for (name, key), pct in targets.items():
        m.fix(name, key, period, m.value(name, key, prior) * (1.0 + pct / 100.0))
