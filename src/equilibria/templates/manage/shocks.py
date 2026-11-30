"""MANAGE's shocks: each a GAMS shock file written as data (ADR-0003).

A MANAGE shock file (``inc/shockFiles/*.inc``) runs in the year loop of
run.gms (:126-131) after ``prepSolve.inc`` (``iterloop.inc`` "run": the year's
rules and ``resLastYear.inc``'s start) and before ``iterloop.inc``
"fixTaxesLambda" (:143), which fixes every tax rate whose shifters are all
fixed at the product of its shifters. Its statements are ``.fx``: a cell fixed
at a multiple of, or a sum with, last year's level. The files of
``data/manage/gha_gtap9_shocks`` (task Baseline, one solved year) are written
here as ``Shock``s:

- ``tariff_half``: ``tImpM0.fx = 0.5·tImpM0.l(t-1)``. ``tImp``'s shifters are
  not declared here (no row reads them); ``tImp = (tImp0 + tImpD0 + tImpD1)·
  tImpM0·tImpM1`` with ``tImp0 = tImp(2014)``, ``tImpD0 = tImpD1 = 0``,
  ``tImpM1 = 1`` in GHA (asserted by test_manage_shocks), so the shock is
  ``tImp × 0.5`` on every import;
- ``vat_up``: ``tVatD0.fx = tVatD0.l(t-1) + 0.02``; ``fix_taxes_from_shifters``
  then fixes ``tVat`` of the produced goods, and ``e_tVat`` moves the free ones;
- ``oil_price``: ``pwmROW`` and ``pweROW`` of c-oil × 1.3;
- ``agri_labour``: ``chixFacAgr("agri", l) × 1.02`` for every labour type;
- ``gov_spending``: ``rshrGDP(gov)`` fixed at 1.1 × last year's level, a cell
  the baseline leaves free (``e_rshrGDPGov`` then drops out, model.inc:3328).

A shock fixes its cells: those the baseline leaves free (``Shock.hold``) go to
``ManageTemplate(hold=...)``, which removes them from the free masks before the
blocks are built (the closure is in the masks); the levels are set by the
``apply_shock`` step from the exercise's shock (``Shock.levels``).

A shock IPOPT does not reach from resLastYear's start in one solve is solved
in ``Shock.steps`` equal steps (``stepped``), the fewest that converge to a
solution with no sign change in a quantity or price (``sign_flips``): the
system has a second root with negative output (tariff_half, two steps), which
GAMS's MCP does not exclude either.

Upstream's redGhg.inc (``hasEmit = 1``: new emission-tax rows) is separate work.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import Field

from equilibria.core.recipe import KindPlan, Period, Recipe, Solver, StepContext
from equilibria.core.steps import freeze_other_periods
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.solver.ipopt import ipopt
from equilibria.templates.manage.blocks.macro import ManageMacro
from equilibria.templates.manage.data import ManageData
from equilibria.templates.manage.steps import (
    advance_year,
    members,
    move_fixed,
    start_from_last_year,
    unread_from_last_year,
)

Key = tuple[str, ...]


@dataclass(frozen=True)
class Change:
    """``var.fx(cell, t) = scale · var.l(cell, t-1) + add`` on every cell
    ``cells`` gives (a function of the GAMS run's sets)."""

    var: str
    cells: Callable[[ManageData], tuple[Key, ...]]
    scale: float = 1.0
    add: float = 0.0


@dataclass(frozen=True)
class Shock:
    """A shock file: its ``.fx`` statements, in file order, and the steps the
    solve takes to reach it (``stepped``; 1: one solve)."""

    name: str
    changes: tuple[Change, ...]
    steps: int = 1

    def levels(self, data: ManageData) -> dict[str, dict[Key, tuple[float, float]]]:
        """The exercise's shock: ``{var: {cell: (scale, add)}}``."""
        out: dict[str, dict[Key, tuple[float, float]]] = {}
        for c in self.changes:
            for key in c.cells(data):
                out.setdefault(c.var, {})[key] = (c.scale, c.add)
        return out

    def cells(self, data: ManageData) -> tuple[tuple[str, Key], ...]:
        """Every ``(var, cell)`` the shock fixes."""
        return tuple((c.var, k) for c in self.changes for k in c.cells(data))


def _all(*key: str) -> Callable[[ManageData], tuple[Key, ...]]:
    return lambda _data: (key,)


def _over(set_name: str, *, before: Key = (), after: Key = ()):  # noqa: ANN202
    """One cell per member of ``set_name``, between ``before`` and ``after``."""

    def cells(data: ManageData) -> tuple[Key, ...]:
        return tuple((*before, m, *after) for m in sorted(members(data, set_name)))

    return cells


SHOCKS: dict[str, Shock] = {
    s.name: s
    for s in (
        # steps: the fewest with which the solve converges and stays economic
        # (``sign_flips``: no quantity or price changes sign), measured
        # 2026-11-29. tariff_half: 1 step does not converge (IPOPT infeasible),
        # 2 converge to a second root with negative output (xp(a-omf) = -14,097,
        # xe(c-omf) = -14,066: 163 quantity and price cells change sign), 3
        # pass. oil_price: 1 step does not converge (internal error); 2 pass on
        # macOS but IPOPT is infeasible at step 2 on Linux CI; 3 pass on both.
        # GAMS's MCP has no bound against that root either (kill_equ.inc kills
        # the lower bounds of xp, xfac, xs, p, ps; setBoundsForCns.inc is in the
        # CNS/NLP branch only); NLPEC reaches the positive one in one solve.
        Shock("tariff_half", (Change("tImp", _over("iImp"), scale=0.5),), steps=3),
        Shock("vat_up", (Change("tVatD0", _all(), add=0.02),)),
        Shock(
            "oil_price",
            (
                Change("pwmROW", _all("c-oil"), scale=1.3),
                Change("pweROW", _all("c-oil"), scale=1.3),
            ),
            steps=3,
        ),
        Shock(
            "agri_labour",
            (Change("chixFacAgr", _over("l", before=("agri",)), scale=1.02),),
        ),
        Shock("gov_spending", (Change("rshrGDP", _over("gov"), scale=1.1),)),
    )
}


def hold_cells(shock: Shock, data: ManageData) -> tuple[tuple[str, Key], ...]:
    """The cells ``shock`` fixes that GAMS's baseline leaves free in the solve
    year: ``ManageTemplate(hold=...)`` takes them out of the free masks."""
    fixed = {k.lower(): v for k, v in data.fixed_2015.items()}
    return tuple(
        (var, key)
        for var, key in shock.cells(data)
        if not any(_strip(k) == key for k in fixed.get(var.lower(), {}))
    )


def _strip(key: Key) -> Key:
    """A GDX key without the vintage ``""`` Python drops."""
    return tuple(k for k in key if k != "")


class ManageMacroNoGovShare(ManageMacro):
    """``ManageMacro`` without ``e_rshrGDPGov``, for a closure that fixes every
    share it would define (gov_spending holds rshrGDP(gov): ``.range = 0``, so
    GAMS drops the row, model.inc:3328). An ``@overwrite`` of ``ManageMacro``
    (ADR-0004): the backend refuses a row family with no row."""

    name: str = Field(default="ManageMacro")

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        if np.any(self.value("rshrGDPGov_rows")):
            raise ValueError("e_rshrGDPGov has rows: use ManageMacro")
        rows = super().setup(set_manager, parameters, variables)
        return [r for r in rows if r.name != "e_rshrGDPGov"]


# ── steps ────────────────────────────────────────────────────────────────────


def apply_shock(ctx: StepContext) -> None:
    """Set the exercise's shock in ``ctx.period``: each cell fixed at
    ``scale · last year's level + add`` (``Shock.levels``). A cell the model
    holds free is an error: the template was built without the shock's
    ``hold`` cells."""
    if ctx.prior is None:
        raise ValueError(f"period {ctx.period.name}: a shock needs a year before it")
    m, t, prior = ctx.model, ctx.period.name, ctx.prior.name
    setattr(m, _PATH, {})  # a new run of the steps starts a new path
    names = set(m.var_names())
    for var, cells in ctx.shock.items():
        if var not in names:
            raise ValueError(f"shock on {var!r}: not a variable of this model")
        held = set(m.fixed_cells(var, t))
        free = sorted(str(k) for k in cells if k not in held)
        if free:
            raise ValueError(
                f"shock on {var!r}: {', '.join(free)} free in {t} (build the "
                "template with the shock's hold cells)"
            )
        last = m.values(var, prior)
        _move_fixed_logged(
            m, var, t, {k: s * last[k] + a for k, (s, a) in cells.items()}
        )


def fix_taxes_from_shifters(ctx: StepContext) -> None:
    """``iterloop.inc`` "fixTaxesLambda" (:20-56) for the rate whose shifters
    the model declares, ``tVat``: on the produced goods (``iAct``), with every
    shifter fixed, ``tVat = (tVat0 + tVatD0 + tVatD1 + tVatD2)·tVatM0·tVatM1·
    tVatM2·(sign(tVat(t-1))·(tmAll - 1) + 1)``. Without a shock it is the level
    ``advance_year`` gave."""
    m, t = ctx.model, ctx.period.name
    if ctx.prior is None:
        return
    prior = ctx.prior.name
    shifters = (
        "tVat0", "tVatD0", "tVatD1", "tVatD2", "tVatM0", "tVatM1", "tVatM2", "tmAll",
    )  # fmt: skip
    if any(set(m.fixed_cells(s, t)) != set(m.var_cells(s, t)) for s in shifters):
        return  # a free shifter: e_tVat defines tVat (none in GHA)
    produced = members(ctx.template.data(), "iAct")
    v = {s: m.values(s, t) for s in shifters}
    last = m.values("tVat", prior)
    held = m.fixed_cells("tVat", t)
    out: dict[Key, float] = {}
    for key in held:
        i, n = key
        if i not in produced:
            continue
        sign = (last[key] > 0) - (last[key] < 0)
        out[key] = (
            (v["tVat0"][key] + v["tVatD0"][()] + v["tVatD1"][(i,)] + v["tVatD2"][(n,)])
            * v["tVatM0"][()]
            * v["tVatM1"][(i,)]
            * v["tVatM2"][(n,)]
            * (sign * (v["tmAll"][()] - 1) + 1)
        )
    _move_fixed_logged(m, "tVat", t, out)


# the fixed cells a shock moved, per model: {(var, period, key): (before, after)}
_PATH = "manage_shock_path"


def _move_fixed_logged(m: Any, var: str, t: str, levels: dict[Key, float]) -> None:
    """``move_fixed``, keeping each moved cell's level before it on the model
    (``stepped``'s path); a cell already logged keeps its first level."""
    path = getattr(m, _PATH, None)
    if path is None:
        path = {}
        setattr(m, _PATH, path)
    before = m.values(var, t)
    for k, v in levels.items():
        first = path.get((var, t, k), (before[k], v))[0]
        path[(var, t, k)] = (first, v)
    move_fixed(m, var, t, levels)


def stepped(steps: int) -> Callable[[Any, Solver], str]:
    """A solve strategy: the shock in ``steps`` equal steps, each solve
    starting from the last one's solution (a homotopy on the shocked cells;
    the last step is the shock itself). For a shock the solver does not reach
    from resLastYear's start in one solve, as GAMS's NLPEC does (its MCP
    reformulation and row scaling are not this model's)."""

    def strategy(model: Any, solver: Solver) -> str:
        path = getattr(model, _PATH, {})
        status = "optimal"
        for n in range(1, steps + 1):
            w = n / steps
            by: dict[tuple[str, str], dict[Key, float]] = {}
            for (var, t, k), (a, b) in path.items():
                by.setdefault((var, t), {})[k] = a + w * (b - a)
            for (var, t), levels in by.items():
                move_fixed(model, var, t, levels)
            status = solver(model)
            if status != "optimal":
                return f"{status} (step {n} of {steps})"
        return status

    return strategy


# The quantity and price families: an economic solution keeps the sign each
# free cell had last year. (Balances and net revenues may change sign: in
# GAMS's runs only yg, govBalance, rgovBalance and fiscalBalance do.)
QUANTITIES_AND_PRICES: frozenset[str] = frozenset(
    {
        "xp", "x", "xs", "xd", "xe", "xm", "xa", "xat", "xfac", "xfd", "xak",
        "kstock", "kaps", "facty", "kapy", "xfmSup",
        "px", "pp", "p", "ps", "pe", "pwe", "pwm", "pxfac", "pxfac_preTax",
        "pxfacInd", "pf", "pa", "paf", "pd", "pda", "pma", "pmarg", "pfmSup",
        "pfmSupD", "pxak", "pexp", "pimp", "pgdpmp", "cpi", "pindh",
    }
)  # fmt: skip


def sign_flips(model: Any, prior: str, t: str) -> list[tuple[str, Key, float, float]]:
    """The free cells of ``t`` in ``QUANTITIES_AND_PRICES`` whose level in
    ``prior`` is strictly signed and changes sign in ``t``: a check that needs
    no reference (a root with negative output fails it)."""
    out: list[tuple[str, Key, float, float]] = []
    for name in sorted(QUANTITIES_AND_PRICES & set(model.var_names())):
        held = set(model.fixed_cells(name, t))
        last, now = model.values(name, prior), model.values(name, t)
        for k, v in now.items():
            if k not in held and last.get(k, 0.0) * v < 0:
                out.append((name, k, last[k], v))
    return out


def manage_shock_year(solver: Solver | None = None, steps: int = 1) -> Recipe:
    """``2014`` (calibrate, no solve) then ``2015`` (shock): the baseline's
    year steps (``manage_one_year``), then the shock file (``apply_shock``) and
    ``fix_taxes_from_shifters``, in run.gms's order (:120-143), then the solve."""
    return Recipe(
        periods=(Period("2014", "calibrate"), Period("2015", "shock")),
        plans={
            "calibrate": KindPlan(before=(freeze_other_periods,)),
            "shock": KindPlan(
                before=(
                    freeze_other_periods,
                    advance_year,
                    start_from_last_year,
                    unread_from_last_year,
                    apply_shock,
                    fix_taxes_from_shifters,
                ),
                solver=solver or ipopt(),
                strategy=stepped(steps),
            ),
        },
    )


def shock_exercise(name: str, template: Any = None) -> Any:
    """``Exercise`` of shock ``name`` on ``template`` (a ``ManageTemplate``; a
    default one when ``None``), built with the shock's hold cells."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.manage.template import ManageTemplate

    shock = SHOCKS[name]
    base = template if template is not None else ManageTemplate()
    data = base.data()
    held = ManageTemplate(
        bau_path=base.bau_path,
        include_reporting=base.include_reporting,
        hold=hold_cells(shock, data),
    )
    inputs = held.calibration().block_inputs()
    overwrite = (
        ()
        if np.any(inputs["values"]["rshrGDPGov_rows"])
        else (ManageMacroNoGovShare(values=inputs["values"], start=inputs["start"]),)
    )
    return Exercise(
        held,
        manage_shock_year(steps=shock.steps),
        shock=shock.levels(data),
        overwrite=overwrite,
    )


__all__ = [
    "QUANTITIES_AND_PRICES",
    "SHOCKS",
    "Change",
    "ManageMacroNoGovShare",
    "Shock",
    "apply_shock",
    "fix_taxes_from_shifters",
    "hold_cells",
    "manage_shock_year",
    "shock_exercise",
    "sign_flips",
    "stepped",
]
