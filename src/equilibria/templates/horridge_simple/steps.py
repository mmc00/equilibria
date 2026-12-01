"""SIMPLE's own steps: apply the recorded shocks from the cmf to the model."""

from __future__ import annotations

from collections.abc import Mapping

from equilibria.core.recipe import StepContext


def apply_shock(ctx: StepContext) -> None:
    """Set the exercise's shock in ``ctx.period``: the instruments' new levels.

    ``ctx.shock`` maps an instrument (e.g. ``afac``, ``pfimp``, ``ftot``) to a
    float (GEMPACK percentage: a shock of -10 means 10% decrease), or to
    ``{(factor, industry): float}`` for indexed instruments. Each shock is
    converted to a level: new = old * (1 + pct/100).

    The instruments are the exogenous variables the closure fixes: afac, ffac,
    fqexp, ftot, pfimp, phi, xfac_i, ffac_i. The cmf specifies which closure
    (fixcap or mobcap) and which cells of which variables change.
    """
    m, period = ctx.model, ctx.period.name
    exo = m.exogenous()
    instruments = {name for name, _ in exo}
    for name, pcts in ctx.shock.items():
        if name not in instruments:
            raise ValueError(
                f"shock on {name!r}: not an instrument of this model "
                f"(instruments: {', '.join(sorted(instruments))})"
            )
        cells = {key for n, key in exo if n == name}
        if isinstance(pcts, Mapping):
            # Indexed shock: {(index, ...): percentage}
            targets = {}
            for key, pct in pcts.items():
                k = key if isinstance(key, tuple) else (key,)
                targets[k] = float(pct)
            missing = sorted(str(k) for k in targets if k not in cells)
            if missing:
                raise ValueError(f"shock on {name!r}: no index {', '.join(missing)}")
        else:
            # Uniform shock: apply the same percentage to every cell
            targets = dict.fromkeys(cells, float(pcts))

        # For each cell, convert GEMPACK % to level: new = old * (1 + pct/100)
        for key in targets:
            old_level = m.value(name, key, "base")
            if old_level is None:
                raise ValueError(f"shock on {name!r}, index {key}: no base value")
            pct = targets[key]
            new_level = float(old_level) * (1.0 + pct / 100.0)
            m.fix(name, key, period, new_level)
