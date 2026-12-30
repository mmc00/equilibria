"""``results``: the view of a solved GTAP exercise, in GEMPACK's names."""

from __future__ import annotations

import logging
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import Any

import pandas as pd

from equilibria.compare.gtap7_report import REPORT_DIMS, REPORT_VARS, ev_pct, report_pct
from equilibria.compare.gtap7_side import (
    _SET,
    EQ_VARS,
    gempack_pct,
    gtap7_rows,
    model_levels,
)

_log = logging.getLogger(__name__)

SUMMARY_COLUMNS = ("EV", "qgdp", "exports", "imports")


@dataclass
class GTAPResults:
    """% changes of a solved exercise by GEMPACK variable, EV and a summary.

    ``tables[var]``: one ``DataFrame`` per GEMPACK % variable of ``gtapv7.tab`` (``qo``,
    ``pm``, ``qxs``, ``ppd``, ``tot``, ``yev``...: ``gtap7.yaml`` plus
    :mod:`equilibria.compare.gtap7_report`; ``gtap7_report.excluded()`` lists the rest
    and why),
    one column ``pct`` (``100 * (post / pre - 1)``), indexed by GEMPACK's sets in
    GEMPACK's order (``qxs``: ``COMM, REG, REG``, exporter then importer); a scalar
    (``pfactwld``) has one row. ``ev``: the EV of each regional household
    (``regional_ev``, or ``family_regional_ev`` on the family backend, in units of
    ``regy``).
    ``summary``: one row per region with ``EV``, ``qgdp`` (real GDP, % change) and
    ``exports``/``imports``, the % change of the sum of the region's ``xw`` out and in.
    ``undefined[var]``: the cells whose level before the shock is 0 (for a price, whose
    quantity is): their % change is undefined, so ``tables`` reports 0 (the 32
    variables of ``gtap7.yaml``) or leaves them out (the rest); GEMPACK reports
    whatever its linearisation leaves there.
    In a terminal or a notebook the object shows its ``summary``.
    """

    tables: dict[str, pd.DataFrame]
    ev: pd.Series
    summary: pd.DataFrame
    undefined: dict[str, set] = field(default_factory=dict)

    def __repr__(self) -> str:
        return repr(self.summary)

    def _repr_html_(self) -> str:
        return self.summary.to_html()


def _table(name: str, cells: dict[tuple[str, ...], float]) -> pd.DataFrame:
    dims = [_SET[d] for d in gtap7_rows()[name].b.dims]
    keys = list(cells)
    if not dims:
        index = pd.RangeIndex(len(keys))
    elif len(dims) == 1:
        index = pd.Index([k[0] for k in keys], name=dims[0])
    else:
        index = pd.MultiIndex.from_tuples(keys, names=dims)
    return pd.DataFrame({"pct": list(cells.values())}, index=index)


def _report_table(name: str, cells: dict[tuple[str, ...], float]) -> pd.DataFrame:
    """A table of ``gtap7_report`` (its GEMPACK sets: ``REPORT_DIMS``)."""
    dims = REPORT_DIMS[name]
    keys = list(cells)
    if not dims:
        index = pd.RangeIndex(len(keys))
    elif len(dims) == 1:
        index = pd.Index([k[0] for k in keys], name=dims[0])
    else:
        index = pd.MultiIndex.from_tuples(keys, names=list(dims))
    return pd.DataFrame({"pct": list(cells.values())}, index=index)


def _trade(levels, regions, pre: str, post: str) -> tuple[dict, dict]:
    xw = levels["xw"]
    out = {r: {pre: 0.0, post: 0.0} for r in regions}
    inn = {r: {pre: 0.0, post: 0.0} for r in regions}
    for (s, _i, d, t), x in xw.items():
        if t in (pre, post):
            out[s][t] += x
            inn[d][t] += x

    def pct(tot):
        return {
            r: 100.0 * (v[post] / v[pre] - 1.0) if v[pre] else 0.0
            for r, v in tot.items()
        }

    return pct(out), pct(inn)


def solved_levels(model: Any, names: Collection[str]) -> dict[str, dict[tuple, float]]:
    """``{var: {(indices..., period): level}}`` of a solved model, on either backend."""
    if getattr(model, "backend", "pyomo") == "family":
        from equilibria.family.altertax.levels import family_levels

        return family_levels(model.mp, names)
    return model_levels(model.pyomo, names)


def solved_ev(
    model: Any, pre: str, post: str, shadow: dict | None = None
) -> dict[str, float]:
    """The regional EV of ``post`` at ``pre`` prices, on either backend: ``regional_ev``
    or ``family_regional_ev``, the same shadow system."""
    if getattr(model, "backend", "pyomo") == "family":
        from equilibria.family.welfare_regional import family_regional_ev

        return family_regional_ev(model, post, pre, shadow=shadow)
    from equilibria.templates.gtap.welfare_regional import regional_ev

    return regional_ev(model.pyomo, post, pre, shadow=shadow)


def _linear(ex: Any, post: str) -> bool:
    """Whether the recipe solves ``post`` with a linear (Johansen) strategy."""
    recipe = getattr(ex, "recipe", None)
    if recipe is None:
        return False
    kind = next((p.kind for p in recipe.periods if p.name == post), None)
    plan = recipe.plans.get(kind) if kind is not None else None
    return bool(getattr(getattr(plan, "strategy", None), "linear", False))


def results(
    ex: Any, pre: str = "check", post: str = "shock", *, linear: bool | None = None
) -> GTAPResults:
    """The % changes from ``pre`` to ``post`` of a solved exercise ``ex``.

    The tables are the GEMPACK translation of ``compare/maps/gtap7.yaml``
    (:func:`equilibria.compare.gtap7_side.gempack_pct`, the rule the AlterTax gates hold
    against GEMPACK): a cell whose ``pre`` is 0 reports 0. Levels come from the Pyomo
    model, or from the family arrays when ``ex.template.backend == "family"``. The EV
    is :func:`~equilibria.templates.gtap.welfare_regional.regional_ev` on Pyomo and
    :func:`~equilibria.family.welfare_regional.family_regional_ev` (the same shadow
    system, on the family arrays) on family.

    ``linear``: the levels are a Johansen solution, translated as the GEMPACK gates
    translate one (``equilibria_side(..., linear=True)``); ``None`` reads it from the
    recipe (``gtap_static(shock_method="johansen")``). Raises ``RuntimeError`` before
    ``ex.run()``, after a run that raised, and when a period the run solved did not
    reach ``"optimal"`` (``Exercise.require_solved``: its levels are not a solution).
    """
    if ex.model is None:
        raise RuntimeError("results: run the exercise first (ex.run())")
    codes = getattr(ex, "codes", None)
    if codes is None:
        raise RuntimeError(
            "results: the exercise's run did not finish (it raised); run it again"
        )
    ex.require_solved()
    if linear is None:
        linear = _linear(ex, post)
    p = ex.template.params
    regions = list(p.sets.r)
    names = (*EQ_VARS, *(v for v in REPORT_VARS if v not in EQ_VARS))
    shadow: dict = {}
    levels = solved_levels(ex.model, names)
    ev_r = solved_ev(ex.model, pre, post, shadow)
    ev = pd.Series(ev_r, name="EV", dtype=float)
    from equilibria.blocks.gtap._derived_params import capital_factors, xscale_data

    xscale = dict(xscale_data(p, p.sets))
    pct, undefined = gempack_pct(levels, xscale, pre, post, linear=linear)
    tables = {name: _table(name, cells) for name, cells in pct.items()}
    endwms = set(p.sets.mf) | set(p.sets.sf)
    more, more_undefined = report_pct(
        levels, pct, xscale, endwms, pre, post, capital_factors(p.sets)
    )
    undefined = {**undefined, **more_undefined}
    more.update(ev_pct(shadow))
    for name, cells in more.items():
        tables[name] = _report_table(name, cells)
    exports, imports = _trade(levels, regions, pre, post)
    qgdp = tables["qgdp"]["pct"]
    summary = pd.DataFrame(
        {
            "EV": [ev.get(r, float("nan")) for r in regions],
            "qgdp": [float(qgdp[r]) for r in regions],
            "exports": [exports[r] for r in regions],
            "imports": [imports[r] for r in regions],
        },
        index=pd.Index(regions, name="REG"),
    )
    _log.info(
        "results: %d GEMPACK variables, %s -> %s, EV %s",
        len(tables),
        pre,
        post,
        {r: round(float(x), 6) for r, x in ev.items()},
    )
    return GTAPResults(tables=tables, ev=ev, summary=summary, undefined=undefined)
