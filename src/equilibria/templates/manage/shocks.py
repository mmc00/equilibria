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
``MANAGE(hold=...)``, which removes them from the free masks before the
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
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
from pydantic import Field

from equilibria.core.recipe import (
    KindPlan,
    Period,
    Recipe,
    Solver,
    StepContext,
    Strategy,
)
from equilibria.core.steps import freeze_other_periods
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks.macro import ManageMacroNoGovShare
from equilibria.templates.manage.calibration import VARIABLES
from equilibria.templates.manage.continuation import (
    BASELINE,
    SOLVED_START,
    BackendStrategy,
    backend_solver,
    on_family,
)
from equilibria.templates.manage.data import BASE_YEAR, GHGS, MANAGEData
from equilibria.templates.manage.projection import from_baseline
from equilibria.templates.manage.recipe import manage_years
from equilibria.templates.manage.run_checks import check_year
from equilibria.templates.manage.steps import (
    advance_year,
    members,
    move_fixed,
    own_levels,
    positive_rate,
    start_from_last_year,
    unread_from_last_year,
)

Key = tuple[str, ...]


@dataclass(frozen=True)
class Change:
    """``var.fx(cell, t) = scale · var.l(cell, t-1) + add`` on every cell
    ``cells`` gives (a function of the GAMS run's sets)."""

    var: str
    cells: Callable[[MANAGEData], tuple[Key, ...]]
    scale: float = 1.0
    add: float = 0.0


@dataclass(frozen=True)
class Shock:
    """A shock file: its ``.fx`` statements, in file order, and the steps the
    solve takes to reach it (``stepped``; 1: one solve)."""

    name: str
    changes: tuple[Change, ...]
    steps: int = 1

    def levels(self, data: MANAGEData) -> dict[str, dict[Key, tuple[float, float]]]:
        """The exercise's shock: ``{var: {cell: (scale, add)}}``."""
        out: dict[str, dict[Key, tuple[float, float]]] = {}
        for c in self.changes:
            for key in c.cells(data):
                out.setdefault(c.var, {})[key] = (c.scale, c.add)
        return out

    def cells(self, data: MANAGEData) -> tuple[tuple[str, Key], ...]:
        """Every ``(var, cell)`` the shock fixes."""
        return tuple((c.var, k) for c in self.changes for k in c.cells(data))


def _all(*key: str) -> Callable[[MANAGEData], tuple[Key, ...]]:
    return lambda _data: (key,)


def _over(set_name: str, *, before: Key = (), after: Key = ()):  # noqa: ANN202
    """One cell per member of ``set_name``, between ``before`` and ``after``."""

    def cells(data: MANAGEData) -> tuple[Key, ...]:
        return tuple((*before, m, *after) for m in sorted(members(data, set_name)))

    return cells


def cell(*key: str) -> Callable[[MANAGEData], tuple[Key, ...]]:
    """The one cell ``key`` (none for a scalar): a ``Change``'s ``cells``."""
    return _all(*key)


def cells_over(
    set_name: str, *, before: Key = (), after: Key = ()
) -> Callable[[MANAGEData], tuple[Key, ...]]:
    """One cell per member of ``set_name`` of the run, between ``before`` and
    ``after``: a ``Change``'s ``cells`` (``cells_over("iImp")``: every import)."""
    return _over(set_name, before=before, after=after)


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


def _arity(var: str, data: MANAGEData) -> int | None:
    """The number of indices of ``var`` (no year, no vintage ``""``), from any
    record of the run; ``None`` when it has none (the GDX leaves out zeros)."""
    for k in data.base.get(var, {}):
        return len(_strip(k))
    for k in data.fixed.get(var, {}):
        return len(_strip(k[:-1] if k and k[-1] in data.years else k))
    return None


def unknown_cells(shock: Shock, data: MANAGEData) -> list[tuple[str, Key]]:
    """The ``(var, cell)`` of ``shock`` that cannot be cells of ``var``: a label
    no set of the run has (a typo), or another number of indices. (A cell the
    GDX has no record of can still be one: the GDX leaves out zero levels.)"""
    labels = {m for members in data.sets.values() for t in members for m in t}
    return [
        (var, key)
        for var, key in shock.cells(data)
        if any(m not in labels for m in key)
        or (n := _arity(var, data)) is not None
        and len(key) != n
    ]


def hold_cells(shock: Shock, data: MANAGEData) -> tuple[tuple[str, Key], ...]:
    """The cells ``shock`` fixes that GAMS's baseline leaves free in the solve
    year: ``MANAGE(hold=...)`` takes them out of the free masks. A cell
    the variable does not have is an error (it would be held at 0)."""
    if bad := unknown_cells(shock, data):
        raise ValueError(_not_cells(shock.name, bad))
    fixed = {k.lower(): v for k, v in data.closure_cells.items()}
    return tuple(
        (var, key)
        for var, key in shock.cells(data)
        if not any(_strip(k) == key for k in fixed.get(var.lower(), {}))
    )


def _not_cells(name: str, bad: list[tuple[str, Key]]) -> str:
    shown = ", ".join(f"{k} is not a cell of {v}" for v, k in bad[:5])
    return f"shock {name!r}: {shown}"


def _strip(key: Key) -> Key:
    """A GDX key without the vintage ``""`` Python drops."""
    return tuple(k for k in key if k != "")


def check_shock(s: Shock, data: MANAGEData) -> None:
    """``ValueError`` unless every variable of ``s`` is one of the run's, every
    change reaches at least one cell, every cell is one of its variable and
    ``s.steps >= 1``."""
    if s.steps < 1:
        raise ValueError(f"shock {s.name!r}: steps must be at least 1, got {s.steps}")
    names = {*data.base, *data.fixed}
    known = {n.lower(): n for n in names}
    # the GDX leaves out a variable that is 0 everywhere: still one of the model's
    names |= {n for n in VARIABLES if n.lower() not in known}
    unknown = sorted({c.var for c in s.changes if c.var not in names})
    if unknown:
        spelt = [
            f"{u} (did you mean {known[u.lower()]}?)"
            for u in unknown
            if u.lower() in known
        ]
        missing = [u for u in unknown if u.lower() not in known]
        raise ValueError(
            f"shock {s.name!r}: not variables of this run: "
            f"{', '.join(spelt + missing)}; names are case-sensitive"
        )
    for c in s.changes:
        try:
            cells = c.cells(data)
        except KeyError as e:  # a set name the run does not have
            raise ValueError(f"shock {s.name!r}: the change on {c.var}: {e}") from e
        if not cells:
            raise ValueError(
                f"shock {s.name!r}: the change on {c.var} reaches no cell "
                "(a set with no members in this run?)"
            )
    if bad := unknown_cells(s, data):
        raise ValueError(_not_cells(s.name, bad))


def checked_levels(
    s: Shock, data: MANAGEData, hold: tuple[tuple[str, Key], ...] = ()
) -> dict[str, dict[Key, tuple[float, float]]]:
    """``s.levels(data)`` after ``check_shock``, and after checking that every cell is
    fixed in the solve year, by the closure of ``data`` or by ``hold``."""
    check_shock(s, data)
    fixed = {
        k.lower(): {_strip(key) for key in v} for k, v in data.closure_cells.items()
    }
    held = set(hold)
    free = [
        (var, key)
        for var, key in s.cells(data)
        if key not in fixed.get(var.lower(), set()) and (var, key) not in held
    ]
    if free:
        shown = ", ".join(f"{v}{k}" for v, k in free[:5])
        raise ValueError(
            f"shock {s.name!r}: {len(free)} cell(s) the baseline leaves free "
            f"({shown}); hold them with "
            "ClosureConfig.baseline().holding(shock, data)"
        )
    return s.levels(data)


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


def ghg_target_from_baseline(ctx: StepContext) -> None:
    """In the first solved year of an emission target, log the path of
    ``emiGHG("GHGs")`` from the baseline's level (no tax) to the target, so that a
    strategy that walks (``continuation``) gets there in steps. From the second
    year on last year's solution already pays the tax. No-op without a target."""
    data, t = ctx.template.data(), ctx.period.name
    if ctx.prior is None or not data.ghg_path or t != data.years[1]:
        return
    m = ctx.model
    setattr(m, _PATH, {("emiGHG", t, (GHGS,)): (data.ghgs[t], data.ghg_path[t])})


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


def shock_path(m: Any, t: str) -> dict[str, dict[Key, tuple[float, float]]]:
    """The fixed cells of ``t`` the shock steps moved: ``(before, after)`` of each."""
    out: dict[str, dict[Key, tuple[float, float]]] = {}
    for (var, period, k), ends in getattr(m, _PATH, {}).items():
        if period == t:
            out.setdefault(var, {})[k] = ends
    return out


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


# the new capital of an activity is 0 when it is under this share of the old one
NO_NEW_CAPITAL = 1e-5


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
    if "xfacNew" in model.var_names():
        # the new capital of an activity that shrinks is 0 up to the solver's
        # tolerance, of either sign: a flip is a negative use that counts
        used, now = model.values("xfac", t), model.values("xfacNew", t)
        last = model.values("xfacNew", prior)
        out += [
            ("xfacNew", k, last[k], v)
            for k, v in now.items()
            if v < -NO_NEW_CAPITAL * abs(used[k])
        ]
    return out


def start_from_baseline(baseline: Any, shocked: str | int) -> Callable:
    """A step for a policy with its own baseline run: a year before ``shocked``, the
    first year of the shock, is the baseline's, so it starts from its solution. From
    another start the solver may reach a second one: with a depreciation of 6 %,
    electronics shut down in 2015, before any shock.

    The year of the shock keeps its usual start, but for the first solved year on
    the family backend, which has no solved year to walk from and takes the shock by
    steps (``Continuation``). A later year has the baseline at hand in case it cannot
    be reached from the year before."""

    def step(ctx: StepContext) -> None:
        t = ctx.period.name
        if ctx.prior is None:
            return
        setattr(ctx.model, BASELINE, baseline.model)
        first = ctx.prior.name == BASE_YEAR and on_family(ctx.model)
        if int(t) > int(shocked) or (int(t) == int(shocked) and not first):
            return
        m, solved = ctx.model, baseline.model
        there = set(solved.var_names())
        for name in m.var_names():
            if name in there:
                free = set(m.var_cells(name, t)) - set(m.fixed_cells(name, t))
                level = solved.values(name, t)
                m.set_values(name, t, {k: level[k] for k in free if k in level})
        setattr(m, SOLVED_START, t)

    return step


def _starting_at(years: Recipe, baseline: Any, shocked: str | int) -> Recipe:
    """``years`` with ``start_from_baseline``, when there is a ``baseline``."""
    if baseline is None:
        return years
    start = start_from_baseline(baseline, shocked)
    plans = dict(years.plans)
    for kind in {"step", "shock"} & set(plans):
        before = list(plans[kind].before)
        before.insert(before.index(unread_from_last_year) + 1, start)
        plans[kind] = replace(plans[kind], before=tuple(before))
    return replace(years, plans=plans)


def manage_shock_year(
    solver: Solver | None = None, steps: int = 1, strategy: Strategy | None = None
) -> Recipe:
    """``2014`` (calibrate, no solve) then ``2015`` (shock): the baseline's
    year steps (``manage_one_year``), then the shock file (``apply_shock``) and
    ``fix_taxes_from_shifters``, in run.gms's order (:120-143), then the solve, by ``strategy`` or in ``steps``
    steps of the shock (``stepped``)."""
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
                solver=positive_rate(solver or backend_solver),
                strategy=strategy or BackendStrategy(steps),
                check=check_year,
            ),
        },
    )


def manage_policy_years(
    start: str | int,
    last: str | int,
    solver: Solver | None = None,
    steps: int = 1,
    strategy: Strategy | None = None,
) -> Recipe:
    """``manage_years(last)`` with a shock in ``start`` that stays: the years
    before it are the baseline's, ``start`` takes the shock, and the years after
    keep it, since ``advance_year`` moves every exogenous cell from the year
    before."""
    first = int(BASE_YEAR) + 1
    if not first <= int(start) <= int(last):
        raise ValueError(f"start = {start}: a year from {first} to {last} expected")
    years = manage_years(last, solver, strategy)
    shocked = manage_shock_year(solver, steps, strategy)
    return Recipe(
        periods=tuple(
            Period(p.name, "shock") if p.name == str(start) else p
            for p in years.periods
        ),
        plans={**years.plans, "shock": shocked.plans["shock"]},
    )


def _on_baseline(base: Any, baseline: Any, last: str | int) -> Any:
    """``base`` with what ``baseline`` found, if there is one."""
    if baseline is None:
        return base
    projection = from_baseline(base.data(), baseline, last)
    return base.model_copy(update={"projection": projection, "dataset": None})


def policy_exercise(
    shock: Shock,
    start: str | int,
    last: str | int,
    template: Any = None,
    baseline: Any = None,
) -> Any:
    """``Exercise`` of ``shock`` from ``start`` on, to ``last``, with real GDP
    free (GAMS's task Simulation). ``template``'s data must have the years.
    ``baseline``: the run ``manage_years`` exercise whose productivity it keeps; data
    with your own projections need it, the others have GAMS's."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.manage.closure import MANAGEClosureConfig
    from equilibria.templates.manage.template import MANAGE

    base = template if template is not None else MANAGE()
    base = _on_baseline(base, baseline, last)
    data = base.data()
    own = {"chixFacL", *own_levels(data)}
    if bad := sorted({c.var for c in shock.changes} & own):
        raise ValueError(
            f"shock {shock.name!r}: {', '.join(bad)} takes the baseline's level in "
            "every year, so the shock would last one year only"
        )
    check_shock(shock, data)
    closure = MANAGEClosureConfig.simulation().holding(shock, data)
    return Exercise(
        MANAGE(
            bau_path=base.bau_path,
            projection=base.projection,
            include_reporting=base.include_reporting,
            backend=base.backend,
            closure=closure,
        ),
        _starting_at(
            manage_policy_years(start, last, steps=shock.steps), baseline, start
        ),
        shock=checked_levels(shock, data.simulation(), closure.hold),
    )


def target_exercise(
    cut: float, last: str | int, template: Any = None, baseline: Any = None
) -> Any:
    """``Exercise`` of an emission target to ``last``, with real GDP free: total
    greenhouse gases on a path that falls below the baseline's (``cut``,
    ``MANAGEData.ghg_target``) and one tax per unit of them that reaches it, whose
    revenue goes to the government. ``template``'s data must have the years;
    ``baseline`` as in ``policy_exercise``."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.manage.closure import MANAGEClosureConfig
    from equilibria.templates.manage.template import MANAGE

    base = template if template is not None else MANAGE()
    base = _on_baseline(base, baseline, last)
    years = _starting_at(manage_years(last), baseline, int(BASE_YEAR) + 1)
    step = years.plans["step"]
    step = replace(step, before=(*step.before, ghg_target_from_baseline))
    return Exercise(
        MANAGE(
            bau_path=base.bau_path,
            projection=base.projection,
            backend=base.backend,
            closure=MANAGEClosureConfig.ghg_target(cut),
        ),
        replace(years, plans={**years.plans, "step": step}),
    )


def shock_exercise(name: str, template: Any = None) -> Any:
    """``Exercise`` of shock ``name`` on ``template`` (a ``MANAGE``; a
    default one when ``None``), built with the shock's hold cells."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.manage.template import MANAGE

    shock = SHOCKS[name]
    base = template if template is not None else MANAGE()
    data = base.data()
    held = MANAGE(
        bau_path=base.bau_path,
        projection=base.projection,
        include_reporting=base.include_reporting,
        backend=base.backend,
        hold=hold_cells(shock, data),
    )
    return Exercise(
        held,
        manage_shock_year(steps=shock.steps),
        shock=shock.levels(data),
    )


__all__ = [
    "QUANTITIES_AND_PRICES",
    "SHOCKS",
    "Change",
    "ManageMacroNoGovShare",
    "Shock",
    "apply_shock",
    "cell",
    "cells_over",
    "check_shock",
    "checked_levels",
    "fix_taxes_from_shifters",
    "hold_cells",
    "manage_policy_years",
    "shock_path",
    "manage_shock_year",
    "policy_exercise",
    "shock_exercise",
    "sign_flips",
    "stepped",
    "target_exercise",
]
