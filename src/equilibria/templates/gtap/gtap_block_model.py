"""Compose the 8 GTAP symbolic blocks into a solvable model (F3 Task 5).

This is the COMPOSER: it assembles the migrated ``equilibria.blocks.gtap`` block
units onto a single ``equilibria.model.Model``, translates that to Pyomo via the
repaired ``PyomoBackend``, applies the monolith's benchmark scaling (so the
warm-start point matches GAMS ``cal.gms``), and hands the result to the EXISTING
multi-period + PATH/IPOPT solve stack (``GTAPMultiPeriodModel`` /
the core driver) unchanged.

Design (mirrors the monolith's ``build_model`` ordering, gtap_model_equations.py:434):

  compose 7 blocks -> PyomoBackend.build -> strip ``_con`` suffix
  -> apply_production_scaling -> align_xi_xaa_post_scaling

The single-period block model produced by :func:`build_block_single_period` is
form-identical to ``GTAPModelEquations.build_model()`` (Task 4: form+domain 0-diff,
same 94 constraint families / 1116 cells / 1330 var cells). The scaling functions
live in ``gtap_benchmark_scaling`` and are shared with the monolith, which keeps
them as one-line delegators — they mutate the model's VarData by name
(``hasattr``-guarded), so they operate correctly on the block model.

This module NO longer imports the monolith. The multi-period reflection inherited
from ``GTAPMultiPeriodModel`` asks ``_build_sp()`` for its SP model, and this class
overrides it; before, it had to monkey-patch
``GTAPModelEquations.build_model``. See ``docs/notes/architecture/monolith_vs_blocks.md``.

:class:`GTAPBlockMultiPeriodModel` subclasses ``GTAPMultiPeriodModel`` and swaps the
single-period model source to the block-composed SP model by overriding
``_build_sp()``, so ``build_vars`` / ``build_equations_intra`` /
``build_equations_fisher`` / ``seed_all_periods`` and the whole solve
path are reused verbatim.

FIDELITY: the monolith ``gtap_model_equations.py`` stays the parity ORACLE and is
never edited. The blocks own the equations; the composer owns the post-registration
scaling + the seed.
"""

from __future__ import annotations

import contextlib
import logging
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.gtap import _ifsub_macros as mac
from equilibria.blocks.gtap import model_cache as _model_cache
from equilibria.blocks.gtap.agents import GTAP_FINAL_DEMAND_AGENTS
from equilibria.core.sets import Set as ESet
from equilibria.model import Model
from equilibria.templates.gtap.gtap_benchmark_scaling import (
    ScalingContext,
    align_xi_xaa_post_scaling,
    apply_production_scaling,
)
from equilibria.templates.gtap.gtap_model_multiperiod import GTAPMultiPeriodModel
from equilibria.templates.gtap.residual_region import (  # noqa: F401 — public API
    AUTO,
    resolve_residual_region,
)

if TYPE_CHECKING:
    from pyomo.environ import ConcreteModel

_log = logging.getLogger(__name__)

# The aggregate-agent set (activities + the four final-demand agents) and the
# tax-stream set gy — mirror the monolith's set construction.
_AGENTS = list(GTAP_FINAL_DEMAND_AGENTS)
_GY = ["pt", "fc", "pc", "gc", "ic", "dt", "mt", "et", "ft", "fs"]


# Dependency order — imported from the blocks package so it stays authoritative.
def _block_classes() -> list[type]:
    import equilibria.blocks.gtap as gtap_blocks

    order = getattr(gtap_blocks, "GTAP_BLOCK_ORDER", None)
    if order is not None:
        return list(order)
    # Fallback to the documented order if the constant is a list of names.
    names = [
        "TradeCETBlock",
        "ProductionSupplyBlock",
        "FactorBlock",
        "ArmingtonBilateralBlock",
        "DemandUtilityBlock",
        "IncomeBlock",
        "ClosureBlock",
    ]
    return [getattr(gtap_blocks, n) for n in names]


def _set_elems(sets: Any) -> dict[str, list[str]]:
    """Set name -> element list, matching the monolith's _add_sets."""
    return {
        "r": list(sets.r),
        "i": list(sets.i),
        "a": list(sets.a),
        "f": list(sets.f),
        "mf": list(sets.mf),
        "sf": list(sets.sf),
        "m": list(sets.m),
        "marg": list(sets.marg),
        "aa": list(sets.a) + _AGENTS,
        "rp": list(sets.r),
        "gy": _GY,
    }


def _mk_unit(
    cls: type,
    sets: Any,
    params: Any,
    residual_region: str,
    if_sub: bool = False,
    savf_flag: str = "capFix",
) -> Any:
    """Instantiate a block, threading residual_region + if_sub + savf_flag for the
    units that declare those fields (others ignore the kwargs)."""
    fields = getattr(cls, "model_fields", {})
    kwargs: dict[str, Any] = {"sets": sets, "params": params}
    if "residual_region" in fields:
        kwargs["residual_region"] = residual_region
    if "if_sub" in fields:
        kwargs["if_sub"] = if_sub
    if "savf_flag" in fields:
        kwargs["savf_flag"] = savf_flag
    return cls(**kwargs)


def _strip_con_suffix(pm: ConcreteModel) -> None:
    """Rename ``{eq}_con`` -> ``{eq}`` so the MCP pairing's forced ``_gams_pairs``
    (which name constraints ``eq_pfeq`` etc.) and the reflection machinery match the
    monolith's constraint names. The bridge emits ``{eq_name}_con``; the monolith
    names them ``{eq_name}``.
    """
    from pyomo.environ import Constraint

    for c in list(pm.component_objects(Constraint, active=True)):
        nm = c.name
        if nm.endswith("_con"):
            base = nm[:-4]
            pm.del_component(c)
            pm.add_component(base, c)


# The 9 ifSUB report equations the monolith deactivates under ifSUB (post-block
# gtap_model_equations.py:7970-7983). Their vars (pfa/pfy/pp_rai/pm/pmcif/pefob/
# pwmg/xwmg/xmgm) become report-only — the tariff/margin wedge is substituted INLINE
# via the M_* macros in the real equations (eq_xweq/eq_pmteq etc., which the blocks
# carry under if_sub=True). Deactivating them here — BEFORE this single-period model
# is used as the reflection source — makes ``build_equations_intra`` (which reflects
# only active constraints) skip them, so the multi-period block model is square
# exactly like the monolith MP (which never reflects them either).
_IFSUB_REPORT_EQS = (
    "eq_pp_rai",
    "eq_xwmg",
    "eq_xmgm",
    "eq_pwmg",
    "eq_pefobeq",
    "eq_pmcifeq",
    "eq_pmeq",
    "eq_pfaeq",
    "eq_pfyeq",
)


# The report VARS the 9 deactivated report eqs used to determine. Under ifSUB the
# monolith substitutes their M_* macro INLINE in the consuming eqs (which the blocks
# do too) AND FIXES these vars (post-block 7985-8035) — otherwise they are orphan
# free columns (no defining eq, absent from every consuming eq) that add spurious DOF
# to the .nl. (Confirmed via .nl column diff: without this the block had 117 extra
# pfa/pfy free columns vs the monolith → non-square shock.)
_IFSUB_REPORT_VARS = (
    "pp_rai",
    "xwmg",
    "xmgm",
    "pwmg",
    "pefob",
    "pmcif",
    "pm",
    "pfa",
    "pfy",
)


def _aridad(fn) -> int:
    """How many INDICES an ifSUB macro takes.

    The macros have the form ``fn(model, p, *indices)`` (except those that take
    ``mode``, which is one more index), so the arity is read from the signature
    instead of being fixed: ``len(k) == 3`` left out ``m_xmgm``, which takes four
    ``(mode, e, c, imp)``, and condemned it to the frozen init although its macro
    existed.
    """
    import inspect

    params_fn = list(inspect.signature(fn).parameters)
    return len([p for p in params_fn if p not in ("model", "p")])


def _apply_ifsub_closure(pm: ConcreteModel, params: Any = None) -> int:
    """The ifSUB closure (see ``_apply_ifsub_closure_cells``).

    On the family state each report variable is fixed from its macro evaluated on whole
    arrays (``family/ifsub_arrays.py``, bitwise the cell-by-cell result); a Pyomo model,
    or a variable whose operands are not aligned with it, goes through the cell-by-cell
    code unchanged.
    """
    from equilibria.family.state import StateModel

    if params is None or not isinstance(pm, StateModel):
        return _apply_ifsub_closure_cells(pm, params)
    from equilibria.family.ifsub_arrays import fix_report_var

    macros = _ifsub_macro_map()
    # Deactivation only. A family StateModel has no constraint components, so this loop
    # is nine lookups returning 0; the fallback call below repeats it for the same cost.
    # Kept (rather than skipped) so a model that does carry the equations stays correct.
    n = _apply_ifsub_closure_cells(pm, params, ())  # deactivation only
    macro_fallos: list[str] = []
    rest: list[str] = []
    for var_name in _IFSUB_REPORT_VARS:
        if pm.component(var_name) is None:
            continue
        fn = macros[var_name]
        if not fix_report_var(pm, params, var_name, fn, _aridad(fn), macro_fallos):
            rest.append(var_name)
    if rest:
        n += _apply_ifsub_closure_cells(pm, params, tuple(rest), macro_fallos)
    _raise_ifsub_failures(macro_fallos, [])
    return n


def _ifsub_macro_map() -> dict[str, Any]:
    return {
        "pfa": mac.m_pfa,
        "pfy": mac.m_pfy,
        "pp_rai": mac.m_pp,
        "pwmg": mac.m_pwmg,
        "pefob": mac.m_pefob,
        "pmcif": mac.m_pmcif,
        "pm": mac.m_pm,
        "xwmg": mac.m_xwmg,
        # xmgm takes FOUR indices (mode, e, c, imp), not three.
        "xmgm": mac.m_xmgm,
    }


def _raise_ifsub_failures(macro_fallos: list[str], fix_fallos: list[str]) -> None:
    if macro_fallos or fix_fallos:
        raise RuntimeError(
            "_apply_ifsub_closure could not fix the ifSUB report vars from "
            "their macro. Silently falling back to the init is the bug this path "
            "fixes, so it raises.\n"
            + "\n".join(
                [f"  failed macro: {m}" for m in macro_fallos[:10]]
                + [f"  failed fix:   {m}" for m in fix_fallos[:10]]
            )
        )


def _apply_ifsub_closure_cells(
    pm: ConcreteModel,
    params: Any = None,
    var_names: tuple[str, ...] = _IFSUB_REPORT_VARS,
    macro_fallos: list[str] | None = None,
) -> int:
    """The ifSUB closure, cell by cell (the Pyomo path).

    Deactivate the 9 report equations AND fix their report
    vars — mirrors the monolith's post-block.

    Deactivating alone left pfa/pfy as orphan free columns (the macros are inline in
    the consuming eqs, so nothing determines them) → non-square. Fixing them removes
    that spurious DOF. Makes the reflected multi-period block model square like the
    monolith MP.

    WHICH value is fixed matters: with no equation to determine them, the fixed value
    IS the final one. ``pfa``/``pfy`` are recomputed from their MACRO (the monolith
    does the same: ``_fix_component(model.pfa[r,f,a], value(_m_pfa(r,f,a)))``, 7156);
    the seed is not frozen. The seed of ``pfa`` is ``pf*(1+rtf)`` with ``rtf`` = NET
    wedge, which has the wrong sign for a subsidized factor: in ``gtap7_15x10``,
    ``pfa[USA,Land,Grains]`` stayed at 0.5652 instead of 1.6240 (``rtf`` = -0.4578
    against the decomposed wedge ``1 + ftrv/evfb - fbep/evfb`` = 1.5579).

    CORRECTION (F3, 2026-09-23): this docstring said that freezing the other
    seven at the init was harmless and that this "is NOT the cause of the MCP
    failure with blocks". Both claims were FALSE, and measuring them is what
    closed F3:

    - Freezing the init makes the difference between routes PERMANENT. Measured
      `pwmg` at 0.001 (monolith) vs 1.0 (blocks), factor 1000, and 11,118 cells
      really different when solving the shock.
    - Extending the macro map from 2 to 9 entries took the MCP gate of
      gtap7_15x10 pure ifSUB=1 from 87.00% to green. This WAS the cause.

    All NINE are now recomputed from their macro. If a macro fails it RAISES:
    silently falling back to the init is exactly the bug this path fixes."""
    from pyomo.environ import value

    n = 0
    _macro_fallos: list[str] = [] if macro_fallos is None else macro_fallos
    _fix_fallos: list[str] = []
    for eq_name in _IFSUB_REPORT_EQS:
        comp = pm.component(eq_name)
        if comp is None:
            continue
        # Deactivate the COMPONENT (not only its data cells): the reflection filter
        # ``component_objects(Constraint, active=True)`` tests the component flag, so
        # a component with all-deactivated cells but still component-active would
        # otherwise be reflected. Deactivating the component makes it skipped.
        n += sum(1 for idx in comp if comp[idx].active)
        comp.deactivate()
    # Recompute from the MACRO before fixing, for all NINE, not only
    # pfa/pfy.  Freezing "the current value" makes the init difference between
    # the two routes (the monolith revalues prices after scaling, blocks seed
    # from the benchmark) PERMANENT: with no equation to determine them, the
    # fixed value is the result.
    #
    # Measured in gtap7_15x10 pure ifSUB=1, values frozen in the SP:
    #   pp_rai 2100/2250 different (0.99180445 vs 1.0)
    #   pefob   660/1500           (1.0000035  vs 1.0)
    #   pwmg    352/1500           (0.001      vs 1.0)  <- factor 1000
    # and 11,118 cells really different in the multi-period model when solving
    # the shock (separating 52,455 of pure floating-point noise).
    _macro = _ifsub_macro_map()
    for var_name in var_names:
        v = pm.component(var_name)
        if v is None:
            continue
        fn = _macro.get(var_name) if params is not None else None
        # Once per variable: reading the signature per cell was 168,750 calls to
        # inspect.signature in gtap7_15x10 (~1 s of the measured build; the
        # profiler showed 3.7 s because it inflates small calls).
        aridad = _aridad(fn) if fn is not None else None
        for k in v:
            vd = v[k]
            if vd.fixed:
                continue
            target = None
            # A macro only applies if its arity matches that of the index: `xmgm`
            # takes four (mode, e, c, imp) and the rest three.
            usa_macro = fn is not None and isinstance(k, tuple) and len(k) == aridad
            if usa_macro:
                try:
                    target = float(value(fn(pm, params, *k)))
                except Exception as exc:  # noqa: BLE001 — collected and re-raised
                    # It does NOT silently fall back to the init: that is exactly
                    # the bug this path fixes (freezing the init makes the
                    # difference between routes PERMANENT; measured `pwmg` at
                    # 0.001 vs 1.0, factor 1000).  A macro that fails is a
                    # defect, not a case to tolerate.
                    _macro_fallos.append(f"{var_name}{k}: {type(exc).__name__} {exc}")
                else:
                    if target is None:
                        _macro_fallos.append(f"{var_name}{k}: the macro returned None")
            if target is None:
                target = float(value(vd))
            # Respect the Var bounds, like the monolith (_fix_component, 7116).
            lb, ub = vd.lb, vd.ub
            if lb is not None and target < float(lb):
                target = float(lb)
            if ub is not None and target > float(ub):
                target = float(ub)
            try:
                vd.fix(target)
            except Exception as exc:  # noqa: BLE001 — re-raised below
                # A cell that cannot be fixed leaves a free column with no equation
                # to determine it: the system is not square and the symptom shows
                # up far from here.  It is collected and raised at the end.
                _fix_fallos.append(f"{var_name}{k}: {type(exc).__name__} {exc}")

    _raise_ifsub_failures(_macro_fallos, _fix_fallos)
    return n


def _fix_no_demand_cells(pm: Any) -> int:
    """Fix the cells WITH NO DEMAND, as the monolith does.

    Two rules, transcribed from gtap_model_equations:

    - ``pa[r,i,aa] = 1.0`` when the agent absorbs neither domestic nor
      imported goods (monolith 2743-2750).  In GAMS these combinations are
      filtered by the domain flags of the equations.
    - ``xaa[r,i,tmg] = 0.0`` in cells with no margin absorption (monolith
      5183-5190).  The block already SKIPS the ``eq_xaa_tmg`` row in those cells
      (``EqXaaTmg`` returns ``None``, commit 65c628c) but did NOT fix the
      column: a row removed without removing the column leaves the system not
      square, which is just what that block's comment says must be avoided.

    The ``pa`` condition is READ from the composed model (``xda``/``xma``)
    instead of re-deriving the monolith's ``agent_trade_cache``: those two Vars
    are initialized from the same benchmark values, and duplicating the cache
    would be a second source of truth that can drift.  Verified to select the
    SAME set of cells as the monolith.

    Returns how many cells it fixed.
    """
    from pyomo.environ import value as _V

    from equilibria.templates.gtap.gtap_parameters import GTAP_MARGIN_AGENT

    n = 0
    pa = getattr(pm, "pa", None)
    xda, xma = getattr(pm, "xda", None), getattr(pm, "xma", None)
    if pa is not None and xda is not None and xma is not None:
        for k in pa:
            vd = pa[k]
            if vd.fixed:
                continue
            try:
                dom = float(_V(xda[k]))
                imp = float(_V(xma[k]))
            except Exception:
                continue
            if dom <= 0.0 and imp <= 0.0:
                with contextlib.suppress(Exception):
                    vd.fix(1.0)
                    n += 1

    xaa = getattr(pm, "xaa", None)
    if xaa is not None:
        for k in xaa:
            if not (isinstance(k, tuple) and len(k) == 3):
                continue
            if str(k[2]) != str(GTAP_MARGIN_AGENT):
                continue
            vd = xaa[k]
            if vd.fixed:
                continue
            if abs(float(_V(vd))) <= 0.0:
                with contextlib.suppress(Exception):
                    vd.fix(0.0)
                    n += 1
    return n


def _fix_cd_welfare(pm: Any, params: Any, sets: Any) -> int:
    """Fix ev/cv in the Cobb-Douglas regions.

    ``eq_ev``/``eq_cv`` do not exist under CD (CDE-only in GAMS,
    model.gms:1322/1328; the INCOME block skips them). A skipped row needs its
    column fixed or the MCP is no longer square: GAMS ``holdfixed``. They are fixed
    at their initialization value: under CD no equation defines welfare, so ev/cv
    are NOT results. Returns how many cells it fixed.
    """
    from pyomo.environ import value as _V

    from equilibria.blocks.gtap import _derived_params as dp

    n = 0
    for r in dp.cd_regions(params, sets):
        for name in ("ev", "cv"):
            var = getattr(pm, name, None)
            if var is None:
                continue
            vd = var[r]
            if not vd.fixed:
                vd.fix(float(_V(vd)))
                n += 1
    return n


def _fix_instruments(pm: Any) -> int:
    """Fix the shock instruments at their benchmark value and register them.

    They are exogenous (GAMS fixes them per period): with no row of their own, a
    free column would break the squareness of the MCP. ``_exogenous_instruments``
    tells the driver not to unfix or reseed them. Returns how many cells it fixed.
    """
    from equilibria.blocks.gtap.shock import SHOCK_INSTRUMENTS
    from equilibria.templates.gtap.instruments import is_free_cell

    # Cells that an @overwrite hook made endogenous: they stay free only in the shock
    # (and in the SP). build_block_single_period sets the mark when it builds the SP,
    # and build_vars copies it from the SP to the multi-period model.
    endo = getattr(pm, "_endogenous_instrument_cells", None) or {}
    n = 0
    present = []
    # The @overwrite targets (b.target) are instruments like the ShockBlock ones.
    for name in (*SHOCK_INSTRUMENTS, *(getattr(pm, "_targets", None) or {})):
        var = getattr(pm, name, None)
        if var is None:
            continue
        present.append(name)
        libres = endo.get(name, frozenset())
        for idx, vd in var.items():
            if libres and is_free_cell(idx, libres):
                continue
            if not vd.fixed:
                vd.fix()
                n += 1
    pm._exogenous_instruments = frozenset(present)
    return n


def compose_block_sp(
    params: Any,
    sets: Any,
    closure: Any = None,
    residual_region: str | None = None,
) -> tuple[Model, list[Any], Any, str | None]:
    """Compose the 7 blocks into an equilibria ``Model`` (no backend yet).

    Returns ``(model, units, targets, residual_region)``. Any backend can translate the
    model: ``build_block_single_period`` hands it to ``PyomoBackend``; the family backend
    records the same blocks.
    """
    if residual_region:
        residual_region = resolve_residual_region(
            params, sets, closure, residual_region
        )
    if_sub = bool(getattr(closure, "if_sub", False))
    savf_flag = str(getattr(closure, "savf_flag", "capFix"))
    setmap = _set_elems(sets)
    model = Model(name="gtap_blocks_sp")
    for name, elems in setmap.items():
        model.add_set(ESet(name=name, elements=elems))
    from equilibria.blocks.gtap.overwrite import (
        add_targets,
        collect_targets,
        endogenous_cells,
        shock_rows,
        with_overwrites,
    )

    units = []
    for cls in _block_classes():
        # The notebook's @overwrite hooks (if any) are applied here, so everyone who
        # builds an SP sees them: build_block_model, the driver and the calibration.
        unit = with_overwrites(
            _mk_unit(
                cls,
                sets,
                params,
                residual_region or "ROW",
                if_sub=if_sub,
                savf_flag=savf_flag,
            )
        )
        units.append(unit)
        model.add_block(unit)

    targets = collect_targets(units)
    add_targets(model, targets)
    return model, units, targets, residual_region


def compose_block_state(
    params: Any,
    sets: Any,
    closure: Any = None,
    residual_region: str | None = None,
) -> tuple[Model, Any]:
    """Compose the blocks and run the composer's post-build steps on ARRAYS.

    The same step functions ``build_block_single_period`` applies to the Pyomo model
    (benchmark scaling, xi/xaa alignment, Fisher snapshot, cell fixes) run here on a
    ``StateModel`` over the Model's variables, so a non-Pyomo backend gets the same
    levels, fixed cells and bounds. The Fisher snapshot is written into the CLOSURE
    block's Parameters (``pf0``, ``xf0``, ``mqfactr_bb``, ``mqfactw_bb``) of the
    returned Model, where the Pyomo path rebuilds its rows instead; equations that read
    those Parameters must be (re)built from the returned Model.

    The Model's own variable values stay at their build-time levels: rules that read
    ``value(var)`` see what they see under ``PyomoBackend``.

    Returns ``(model, state)``. With ifSUB=1, ``state.ifsub_skipped`` names the
    report equations a backend must not record.
    """
    from equilibria.blocks.gtap.overwrite import endogenous_cells, shock_rows
    from equilibria.family.state import StateModel

    if_sub = bool(getattr(closure, "if_sub", False))
    model, units, targets, residual_region = compose_block_sp(
        params, sets, closure, residual_region
    )
    state = StateModel(model)
    state._endogenous_instrument_cells = endogenous_cells(units)
    state._targets = targets
    state._shock_rows = shock_rows(units)

    ctx = ScalingContext(
        params=params, sets=sets, residual_region=residual_region or "NAmerica"
    )
    apply_production_scaling(state, ctx)
    align_xi_xaa_post_scaling(state, ctx)

    snap, agg = _fisher_snapshot(state)
    regions, facs, acts = snap["regions"], snap["facs"], snap["acts"]
    cube = [[[0.0] * len(acts) for _ in facs] for _ in regions]
    for name in ("pf0", "xf0"):
        arr = np.array(cube)
        for i, r in enumerate(regions):
            for j, f in enumerate(facs):
                for k, a in enumerate(acts):
                    arr[i, j, k] = snap[name][(r, f, a)]
        _set_param(model, state, name, arr)
    _set_param(
        model, state, "mqfactr_bb", np.array([snap["mqfactr_bb"][r] for r in regions])
    )
    _set_param(model, state, "mqfactw_bb", np.array([snap["mqfactw_bb"]]))
    _fisher_reseed(state, agg, regions)
    state.fisher = snap

    # ifSUB=1: the 9 report rows are left out of the recording (the Pyomo path
    # deactivates them) and their report vars are fixed from the macros.
    state.ifsub_skipped = _IFSUB_REPORT_EQS if if_sub else ()
    if if_sub:
        _apply_ifsub_closure(state, params)

    _fix_no_demand_cells(state)
    _fix_cd_welfare(state, params, sets)
    _fix_instruments(state)
    state._residual_region = residual_region
    return model, state


def _set_param(model: Model, state: Any, name: str, value: np.ndarray) -> None:
    """Overwrite a Parameter's values in the Model and in the state's view of it."""
    p = model.parameter_manager.get(name)
    p.value = np.asarray(value, dtype=float).reshape(np.shape(p.value))
    comp = state.find_component(name)
    if comp is not None:
        comp.data = p.value.reshape(comp.data.shape)


def build_block_single_period(
    params: Any,
    sets: Any,
    closure: Any = None,
    residual_region: str | None = None,
    apply_scaling: bool = True,
) -> ConcreteModel:
    """Compose the 7 blocks into a single-period Pyomo model.

    Steps: build an ``equilibria.model.Model`` (sets before blocks), add each block
    in dependency order, translate via ``PyomoBackend``, strip the ``_con`` suffix,
    and (default) apply the monolith's benchmark scaling so the warm-start matches
    GAMS. Returns the Pyomo ``ConcreteModel``.
    """
    from equilibria.blocks.gtap.overwrite import endogenous_cells, shock_rows

    model, units, targets, residual_region = compose_block_sp(
        params, sets, closure, residual_region
    )
    if_sub = bool(getattr(closure, "if_sub", False))
    backend = PyomoBackend()
    # Each ifSUB macro instance (M_PM[e,c,imp], ...) is built ONCE and shared by
    # all the rows that use it; the multi-period copy (build_equations_all_periods)
    # copies it once per period. In 20x41 the per-row copies were ~2/3 of the
    # expression nodes.
    with mac.sharing() as _shared:
        backend.build(model)
    pm = backend.pyomo_model
    pm._ifsub_shared = {id(e): e for e in _shared.values()}
    _strip_con_suffix(pm)
    pm._endogenous_instrument_cells = endogenous_cells(units)
    pm._targets = targets
    pm._shock_rows = shock_rows(units)

    if apply_scaling:
        # The benchmark scaling lives in its own module: it mutates the model's
        # VarData by name (with a hasattr guard), so it runs on the block-composed
        # model the same as on the monolith's build_model().
        ctx = ScalingContext(
            params=params,
            sets=sets,
            residual_region=residual_region or "NAmerica",
        )
        apply_production_scaling(pm, ctx)
        align_xi_xaa_post_scaling(pm, ctx)

        # Composer carry (blocks/gtap/__init__.py item 3): the CLOSURE block seeds
        # pf0/xf0/mqfact*_bb from the UN-scaled benchmark; the monolith snapshots
        # them from the already SCALED model. It goes here, with the final levels.
        apply_fisher_snapshot_overwrite(pm)

    if if_sub:
        _apply_ifsub_closure(pm, params)

    _fix_no_demand_cells(pm)
    _fix_cd_welfare(pm, params, sets)
    _fix_instruments(pm)

    pm._residual_region = residual_region
    return pm


class GTAPBlockMultiPeriodModel(GTAPMultiPeriodModel):
    """Multi-period GTAP model sourced from the composed symbolic blocks.

    Identical to ``GTAPMultiPeriodModel`` except the single-period model reflected
    into the multi-period structure is the block-composed one
    (:func:`build_block_single_period`) rather than
    ``GTAPModelEquations().build_model()``. All downstream machinery (var reflection,
    constraint substitution, Fisher rows, seeding, and the
    driver) is inherited unchanged — the block SP model is form-identical to the
    monolith SP (Task 4), so the reflection produces an identical multi-period model.
    """

    def _block_sp(self) -> ConcreteModel:
        """The block-composed SP model.

        Extension point for SUBCLASSES: ``GTAPLogLevelsMultiPeriodModel`` overrides
        it to return the log-wrapped model. Keeping the name is what keeps that
        chain working.
        """
        return build_block_single_period(
            self.params, self.sets, self.closure, self.residual_region
        )

    def build_sets(self) -> ConcreteModel:
        """Mark the model with its origin, in addition to building the sets.

        The driver replicates `.fixed`/`lb`/`ub` from a reference SP and the
        source HAS to be the same one that built the model: mixing a monolith
        model with a blocks SP leaves the fixing misaligned (measured in
        gtap7_3x3 pure ifSUB=1: codes {base:1, check:0, shock:0}).
        """
        m = super().build_sets()
        m._sp_source = "blocks"
        return m

    def _build_sp(self) -> ConcreteModel:
        """The SP model that the parent's multi-period reflection will read.

        The only point where it differs from ``GTAPMultiPeriodModel``: the parent
        calls this method each time it needs an SP, so overriding it is enough for
        ALL its machinery (Var reflection, Constraint substitution, Fisher rows) to
        work on blocks. Before, this was done by monkey-patching
        ``GTAPModelEquations.build_model``.

        Delegates to ``_block_sp`` so that subclasses still have a single point to
        override.
        """
        return self._block_sp()

    def build_vars(self, m: ConcreteModel) -> ConcreteModel:
        """Reflect Var families from the block SP model (×3 periods).

        Copy of the parent's reflection with the SP source swapped to the block
        model. Kept in lockstep with ``GTAPMultiPeriodModel.build_vars``: it also
        returns the SP it read, for ``build_equations_all_periods(m, sp=...)``.
        """
        from pyomo.environ import NonNegativeReals, Var

        from equilibria.templates.gtap.gtap_model_multiperiod import PERIODS, _astuple

        sp_model = self._block_sp()
        periods = list(PERIODS)

        for v in sp_model.component_objects(Var, active=True):
            name = v.name
            first_key = next(iter(v)) if v.is_indexed() else None
            first_data = v[first_key] if v.is_indexed() else v[None]
            try:
                domain = first_data.domain
            except Exception:
                domain = NonNegativeReals

            if v.is_indexed():
                new_index = [(*_astuple(k), t) for k in v.index_set() for t in periods]
                sp_vals: dict = {}
                for k in v.index_set():
                    try:
                        sp_vals[_astuple(k)] = float(v[k].value)
                    except (TypeError, ValueError):
                        sp_vals[_astuple(k)] = 1.0

                def _mk_init(vals_dict):
                    def _init(_m, *key):
                        *orig, _t = key
                        return vals_dict.get(tuple(orig), 1.0)

                    return _init

                init_fn = _mk_init(sp_vals)
            else:
                new_index = [(t,) for t in periods]
                try:
                    sp_val = float(first_data.value)
                except (TypeError, ValueError):
                    sp_val = 1.0

                def _mk_scalar_init(val):
                    def _init(_m, t):
                        return val

                    return _init

                init_fn = _mk_scalar_init(sp_val)

            doc = v.doc if hasattr(v, "doc") and v.doc else ""
            setattr(m, name, Var(new_index, within=domain, initialize=init_fn, doc=doc))

        # Shock instruments (ShockBlock): the reflection copies them per period but
        # does not copy .fixed. They are fixed here, in the 3 periods, at their
        # benchmark value, so that EVERY build path (build_block_model or the gates,
        # which build the model step by step) has them fixed and registered. If they
        # were left free, replicate_reference would fix them at the shock SP's value
        # and the +10% tariff would enter every equation live.
        m._endogenous_instrument_cells = dict(
            getattr(sp_model, "_endogenous_instrument_cells", {}) or {}
        )
        m._targets = dict(getattr(sp_model, "_targets", {}) or {})
        m._shock_rows = frozenset(getattr(sp_model, "_shock_rows", ()) or ())
        _fix_instruments(m)
        return sp_model

    def build_equations_all_periods(self, m: ConcreteModel, *args, **kwargs) -> None:
        """The parent's reflection, then the @overwrite rows only in the shock
        (``shock_only``)."""
        from equilibria.blocks.gtap.overwrite import shock_only

        super().build_equations_all_periods(m, *args, **kwargs)
        shock_only(m)

    def build_equations_intra(self, m: ConcreteModel, period: str) -> None:
        """Same as ``build_equations_all_periods``, one period at a time."""
        from equilibria.blocks.gtap.overwrite import shock_only

        super().build_equations_intra(m, period)
        shock_only(m)


def build_block_model(
    params: Any,
    sets: Any,
    closure: Any,
    residual_region: str,
    base_calibrated: bool = False,
    ref_gdx: Any = None,
) -> tuple[ConcreteModel, GTAPBlockMultiPeriodModel]:
    """Build the full multi-period block-composed GTAP model (unseeded).

    Returns ``(pyomo_model, mp)``. Seed with ``mp.seed_all_periods(m, gdx)``; to
    build and solve on the core driver use ``Exercise(GTAP(...), gtap_static(...))``.

    ``base_calibrated`` (F3.5, default ``False`` = faithful-to-GAMS): when ``True``,
    run the settle solve once via ``FactorBlock.calibrate_base`` and stamp the
    settled check-period point on ``m._settled_seed`` (and ``m._base_calibrated``),
    so the driver seeds the base from it and solves ``base→shock`` (no check).
    The default path is byte-unchanged; ``calibrate_base`` builds its own settle
    model with ``base_calibrated=False`` (no recursion).

    ``residual_region="auto"`` (capFix only) picks it; see resolve_residual_region.
    """
    from equilibria.blocks.gtap.overwrite import overwrite

    # One user-facing build: warns about @overwrite hooks left from a previous one
    # (#214). The builds made inside it (settle, capFlex risk) are part of it.
    with overwrite.building():
        return _build_block_model(
            params, sets, closure, residual_region, base_calibrated, ref_gdx
        )


def _build_block_model(
    params: Any,
    sets: Any,
    closure: Any,
    residual_region: str,
    base_calibrated: bool = False,
    ref_gdx: Any = None,
) -> tuple[ConcreteModel, GTAPBlockMultiPeriodModel]:
    """The body of ``build_block_model``, without the build mark."""
    residual_region = resolve_residual_region(params, sets, closure, residual_region)
    # Propagate the value-added subsidy basis from the closure onto params, so
    # the pure derivation recipes (_va_wedge in _derived_params) and the driver's
    # per-period recalibration read it without threading closure through their
    # signatures. Default "gams" leaves the faithful-to-GAMS path byte-unchanged;
    # the gtap7_gempack closure sets "gempack" (EVFP subsidy basis) and recalibrates
    # gx/ava with the data's factor wedge (calibration ran at load, closure-blind).
    params.set_va_subsidy_basis(getattr(closure, "va_subsidy_basis", "gams"))
    # Same for unit_sigma: "gempack" undoes the load's #192 guard of the production
    # nests and the blocks write every nest at sigma = 1 as exact Cobb-Douglas
    # (blocks/gtap/_cd.py); "gams" leaves the parameters as they are.
    params.set_unit_sigma(getattr(closure, "unit_sigma", "gams"))

    # capFlex needs risk[r] = rorg/rore(r) at the benchmark (cal.gms:684, from the data)
    # BEFORE the multi-period model folds mutable params to numbers (gtap_model_multiperiod
    # substitutes every mutable ParamData by its value). Stash it on params so the
    # DemandUtilityBlock reads it in setup().
    from equilibria.blocks.gtap.capflex_risk import stamp_capflex_risk

    stamp_capflex_risk(params, closure)

    mp = GTAPBlockMultiPeriodModel(
        sets, params, closure, residual_region=residual_region
    )

    # Built-model disk cache (OPT-IN, EQUILIBRIA_GTAP_MODEL_CACHE=1). Building the
    # 20x41 costs ~4 min; loading the same model back costs ~1.35 min — measured 3.6x
    # with byte-identical parity from both paths (94.5% within-1pp, 0.1523pp, code=1).
    # Only `m` is cached: `mp` is the builder and is cheap to re-instantiate (the line
    # above), while `m` is the 631k-constraint object that costs the minutes.
    # The key covers the input data (content, not paths) AND the source of the code
    # folders that build and solve the model, so an edited equation or a regenerated
    # .har can never be served a stale model. See blocks/gtap/fingerprint.py.
    _mc = None
    _mc_key = None
    if _model_cache.enabled():
        # cache_key returns None when it cannot cover every input that shapes the
        # model; that means SKIP the cache, never fall back to a partial key.
        _mc_key = _model_cache.cache_key(
            params, closure, residual_region, base_calibrated, ref_gdx=ref_gdx
        )
        if _mc_key is not None:
            _mc = _model_cache
            _cached = _mc.load(_mc_key)
            if _cached is not None:
                return _cached, mp

    m = mp.build_sets()
    sp = mp.build_vars(m)
    mp.build_equations_all_periods(m, sp=sp)
    del sp  # so it does not outlive the build
    mp.build_equations_fisher(m)
    # The instruments are already fixed and registered in build_vars; the registry
    # travels with the model (and with the model cache).
    m._residual_region = residual_region
    m._base_calibrated = base_calibrated
    m._settled_seed = None
    # fctts is not a component of the multi-period model (it is folded into a
    # literal); shocks.apply_shock reads it to turn the GEMPACK % of tfe into
    # fcttx levels.
    from equilibria.blocks.gtap import _derived_params as _dp

    m._fctts = _dp.fctts_data(params, sets)
    if base_calibrated:
        from equilibria.blocks.gtap.factor import FactorBlock

        _fb = FactorBlock(sets=sets, params=params)
        # The settle runs on this SAME m and leaves it as it was: before, it built a
        # second identical model (in 15x10, 8 of the 14.5 s of the calibration).
        m._settled_seed = _fb.calibrate_base(
            params, sets, closure, residual_region, ref_gdx=None, model=m
        )
    if _mc is not None:
        _mc.save(_mc_key, m)
    return m, mp


def _fisher_snapshot(pm: Any) -> tuple[dict[str, Any], Any]:
    """The composer's post-scaling Fisher snapshot, read off any Pyomo-like model.

    Returns ``(snapshot, agg)``: the snapshot holds ``regions``/``facs``/``acts``,
    ``pf0``/``xf0`` (current pf/xf levels), ``xscale`` and the constants
    ``mqfactr_bb``/``mqfactw_bb``; ``agg(kind, region)`` is one Fisher aggregate over
    the live pf/xf (a Pyomo expression on a Pyomo model, a number on a StateModel).
    """
    from pyomo.environ import value as _value

    regions = [str(r) for r in pm.r]
    facs = [str(f) for f in pm.f]
    acts = [str(a) for a in pm.a]

    def _lvl(comp_name: str, key: tuple) -> float:
        comp = pm.find_component(comp_name)
        if comp is None:
            return 0.0
        try:
            return float(_value(comp[key]))
        except Exception:  # noqa: BLE001 - an absent cell contributes nothing
            return 0.0

    # The post-scaling snapshot: exactly what the monolith reads off the model.
    pf0 = {
        (r, f, a): _lvl("pf", (r, f, a)) for r in regions for f in facs for a in acts
    }
    xf0 = {
        (r, f, a): _lvl("xf", (r, f, a)) for r in regions for f in facs for a in acts
    }
    xscale = {(r, a): _lvl("xscale", (r, a)) or 1.0 for r in regions for a in acts}

    mqfactr_bb: dict[str, float] = {}
    mqfactw_bb = 0.0
    for r in regions:
        s_reg = 0.0
        for f in facs:
            for a in acts:
                xs = xscale[(r, a)]
                if xs <= 1e-12:
                    continue
                s_reg += pf0[(r, f, a)] * xf0[(r, f, a)] / xs
        mqfactr_bb[r] = s_reg if s_reg > 0.0 else 1.0
        mqfactw_bb += s_reg
    if mqfactw_bb <= 0.0:
        mqfactw_bb = 1.0

    def _agg(kind: str, region: str | None):
        """One aggregate of the Fisher ratio, over the live pf/xf Vars."""
        total = 0.0
        for r in [region] if region else regions:
            for f in facs:
                for a in acts:
                    xs = xscale[(r, a)]
                    if xs <= 1e-12:
                        continue
                    if kind == "bs":
                        total = total + pf0[(r, f, a)] * pm.xf[r, f, a] / xs
                    elif kind == "ss":
                        total = total + pm.pf[r, f, a] * pm.xf[r, f, a] / xs
                    else:  # "sb"
                        if xf0[(r, f, a)] <= 0.0:
                            continue
                        total = total + pm.pf[r, f, a] * xf0[(r, f, a)] / xs
        return total

    snap = {
        "regions": regions,
        "facs": facs,
        "acts": acts,
        "pf0": pf0,
        "xf0": xf0,
        "xscale": xscale,
        "mqfactr_bb": mqfactr_bb,
        "mqfactw_bb": mqfactw_bb,
    }
    return snap, _agg


def _fisher_reseed(pm: Any, agg: Any, regions: list[str]) -> None:
    """Reseed mfw_*/mfr_* at the post-scaling aggregates (see the caller)."""
    from pyomo.environ import value as _value

    for tag in ("bs", "sb", "ss"):
        w = pm.find_component(f"mfw_{tag}")
        if w is not None:
            w.set_value(float(_value(agg(tag, None))), skip_validation=True)
        rv = pm.find_component(f"mfr_{tag}")
        if rv is not None:
            for r in regions:
                rv[r].set_value(float(_value(agg(tag, r))), skip_validation=True)


def apply_fisher_snapshot_overwrite(pm: ConcreteModel) -> dict[str, Any]:
    """Rebuild the factor-price Fisher rows against the POST-SCALING snapshot.

    ``blocks/gtap/__init__.py`` item 3 states this is the composer's job::

        The composer MUST snapshot pf0=pf.l, xf0=xf.l and recompute
        mqfactr_bb=sum_{f,a} pf0*xf0/xscale (and mqfactw_bb globally) from the
        SCALED model, OVERWRITE the CLOSURE block's pf0/xf0/mqfactr_bb/
        mqfactw_bb Params

    Nothing was doing it. The CLOSURE block seeds ``xf0`` from the UN-scaled
    benchmark (``_vfm_init``), while the monolith snapshots ``xf.l`` after
    ``apply_production_scaling``. Measured on gtap7_3x3: the two differ by exactly
    ``xscale`` — 10.0 in 26 of 45 cells — and ``mqfactw_bb`` comes out 3020.22
    against the monolith's 66.75, a factor of 45.2. ``pf0`` already matches.

    The Params are immutable, so their values are already folded into the
    constraint expressions and cannot be reassigned: the rows themselves are
    rebuilt here from post-scaling ``xf``/``pf`` levels.

    Both backends were carrying the un-scaled value, so this bias cancelled in any
    POI-vs-Pyomo comparison and only shows against the monolith or GAMS.

    Returns a summary of what was rebuilt.
    """
    from pyomo.environ import Constraint
    from pyomo.environ import sqrt as _sqrt

    snap, _agg = _fisher_snapshot(pm)
    regions = snap["regions"]
    mqfactr_bb, mqfactw_bb = snap["mqfactr_bb"], snap["mqfactw_bb"]

    rebuilt: list[str] = []

    # The aggregates keep their own rows (the Fase-0 split): wide but linear, so
    # they never reach the symbolic differentiator.
    for tag in ("bs", "sb", "ss"):
        name = f"eq_mfw_{tag}"
        if pm.find_component(name) is not None:
            pm.del_component(name)
            pm.add_component(
                name,
                Constraint(expr=getattr(pm, f"mfw_{tag}") == _agg(tag, None)),
            )
            rebuilt.append(name)

        rname = f"eq_mfr_{tag}"
        if pm.find_component(rname) is not None:
            pm.del_component(rname)
            pm.add_component(
                rname,
                Constraint(
                    pm.r,
                    rule=lambda _m, r, _t=tag: (
                        getattr(_m, f"mfr_{_t}")[r] == _agg(_t, r)
                    ),
                ),
            )
            rebuilt.append(rname)

    # The Fisher indices themselves, now over the recomputed constants.
    if pm.find_component("eq_pwfact") is not None:
        pm.del_component("eq_pwfact")
        pm.add_component(
            "eq_pwfact",
            Constraint(
                expr=pm.pwfact
                == _sqrt((pm.mfw_sb / mqfactw_bb) * (pm.mfw_ss / (pm.mfw_bs + 1e-12)))
            ),
        )
        rebuilt.append("eq_pwfact")

    if pm.find_component("eq_pfact") is not None:
        pm.del_component("eq_pfact")
        pm.add_component(
            "eq_pfact",
            Constraint(
                pm.r,
                rule=lambda _m, r: (
                    _m.pfact[r]
                    == _sqrt(
                        (_m.mfr_sb[r] / mqfactr_bb[r])
                        * (_m.mfr_ss[r] / (_m.mfr_bs[r] + 1e-12))
                    )
                ),
            ),
        )
        rebuilt.append("eq_pfact")

    # Reseed the auxiliary Vars. The rebuilt rows compute the post-scaling
    # aggregate, but the level of mfw_*/mfr_* stays at the value the block seeded
    # them with (unscaled): leaving it so puts a residual of ~2 in eq_pfact, just
    # where the benchmark must start at zero.
    _fisher_reseed(pm, _agg, regions)

    return {
        "rebuilt": rebuilt,
        "mqfactw_bb": mqfactw_bb,
        "mqfactr_bb": mqfactr_bb,
    }
