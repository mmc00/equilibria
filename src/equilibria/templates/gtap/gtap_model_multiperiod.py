"""GTAP altertax MULTI-PERIOD builder. Does NOT touch the single-period
gtap_model_equations. Builds a ConcreteModel with an axis t={base,check,shock}
(the structure of the GAMS loop(tsim)) so that the inter-temporal Fisher links are
Jacobian rows."""

from __future__ import annotations

import contextlib

from pyomo.environ import ConcreteModel, Set

from equilibria.blocks.gtap.periods import PERIODS, as_key

from .gtap_sets import declare_pyomo_sets

__all__ = ["PERIODS"]


_astuple = as_key


class _SharedCopies(dict):
    """Substitutions of one period that copy shared expressions on demand.

    ``ExpressionReplacementVisitor`` asks ``id(child) in substitute`` for every
    node. If the child is a shared instance of the SP, it is copied the first time
    (with these same substitutions, so nested ones are shared too) and the
    following rows get that same copy. The keys are ids of objects that the SP
    keeps alive, so they are not recycled during the copy.
    """

    def __init__(self, base: dict, shared: dict) -> None:
        super().__init__(base)
        self._shared = shared
        self._copying: set = set()

    def __contains__(self, key: object) -> bool:
        if dict.__contains__(self, key):
            return True
        expr = self._shared.get(key)
        # The visitor also asks about the root being copied: not that one.
        if expr is None or key in self._copying:
            return False
        from pyomo.core.expr.visitor import ExpressionReplacementVisitor

        self._copying.add(key)
        try:
            copia = ExpressionReplacementVisitor(substitute=self).walk_expression(expr)
        finally:
            self._copying.discard(key)
        self[key] = copia
        return True


class GTAPMultiPeriodModel:
    def __init__(self, sets, params, closure=None, residual_region: str | None = None):
        self.sets = sets
        self.params = params
        self.closure = closure
        if residual_region:
            from equilibria.templates.gtap.residual_region import (
                resolve_residual_region,
            )

            residual_region = resolve_residual_region(
                params, sets, closure, residual_region
            )
        self.residual_region = residual_region

    def _build_sp(self) -> ConcreteModel:
        """Build the single-period model that the multi-period reflection reads.

        Extension point: all the machinery below (Var reflection, Constraint
        substitution, Fisher rows) needs ONE SP model and does not care who built
        it. ``GTAPBlockMultiPeriodModel`` overrides it to return the block-composed
        model; before, it got the same by monkey-patching
        ``GTAPModelEquations.build_model``.

        A fresh instance on every call, as the sites it replaces did:
        ``build_model()`` mutates the builder, so reusing a single one would couple
        calls that are independent today.

        The import is LOCAL on purpose: the monolith is a manual reference, and the
        block path overrides this method, so it must not load it just for building
        a multi-period model.
        """
        from equilibria.blocks.gtap.overwrite import require_blocks

        from .gtap_model_equations import GTAPModelEquations

        require_blocks("GTAPMultiPeriodModel (monolith)")
        return GTAPModelEquations(
            self.sets,
            self.params,
            self.closure,
            residual_region=self.residual_region,
        ).build_model()

    def build_sets(self) -> ConcreteModel:
        from pyomo.environ import Param

        m = ConcreteModel()
        declare_pyomo_sets(m, self.sets)  # current r,a,i,f,...
        m.t = Set(initialize=list(PERIODS), ordered=True)
        m.t0 = Set(initialize=["base"], ordered=True)

        # ── Time-invariant benchmark Params needed by apply_closure ──────────
        # apply_closure (GTAPSolver) checks tmarg[r,i,rp] and amgm[mg,r,i,rp]
        # to decide which margin vars to fix at zero.  Single-period build_model()
        # creates these Params automatically; the multi-period model does not, so
        # apply_closure falls back to tmarg=0 → fixes ALL margin vars (Cause 2).
        # Build them here from params.benchmark.vtwr/vcif/vfob (same formula as
        # GTAPModelEquations._build_trade_margin_params, lines 1787-1810).
        bm = self.params.benchmark
        sets = self.sets
        tmarg_data: dict = {}
        amgm_data: dict = {}
        for r in sets.r:
            for i in sets.i:
                for rp in sets.rp if hasattr(sets, "rp") else sets.r:
                    vtwr_total = (
                        sum(
                            float(bm.vtwr.get((r, i, rp, mg), 0.0) or 0.0)
                            for mg in sets.m
                        )
                        if hasattr(bm, "vtwr")
                        else 0.0
                    )
                    vcif = (
                        float(bm.vcif.get((r, i, rp), 0.0) or 0.0)
                        if hasattr(bm, "vcif")
                        else 0.0
                    )
                    vfob = (
                        float(bm.vfob.get((r, i, rp), 0.0) or 0.0)
                        if hasattr(bm, "vfob")
                        else 0.0
                    )
                    xw_bench = (
                        float(bm.vxsb.get((r, i, rp), 0.0) or 0.0)
                        if hasattr(bm, "vxsb")
                        else 0.0
                    )
                    if xw_bench <= 0.0 and hasattr(bm, "vxmd"):
                        xw_bench = float(bm.vxmd.get((r, i, rp), 0.0) or 0.0)
                    tmarg_val = (
                        max(vcif - vfob, 0.0) / max(xw_bench, 1e-12)
                        if xw_bench > 0.0
                        else 0.0
                    )
                    tmarg_data[(r, i, rp)] = tmarg_val
                    if vtwr_total > 0.0:
                        for mg in sets.m:
                            flow = (
                                float(bm.vtwr.get((r, i, rp, mg), 0.0) or 0.0)
                                if hasattr(bm, "vtwr")
                                else 0.0
                            )
                            amgm_data[(mg, r, i, rp)] = (
                                flow / vtwr_total if vtwr_total > 0.0 else 0.0
                            )

        m.tmarg = Param(
            m.r,
            m.i,
            m.r,  # (r, i, rp) — rp shares the r domain
            initialize=tmarg_data,
            default=0.0,
            doc="trade-margin rate (vcif-vfob)/xw_bench",
        )
        m.amgm = Param(
            m.m,
            m.r,
            m.i,
            m.r,  # (mg, r, i, rp)
            initialize=amgm_data,
            default=0.0,
            doc="margin-good share in total margin demand",
        )

        # This class builds its equations with the MONOLITH, so it declares it.
        # The driver replicates `.fixed`/`lb`/`ub` from a reference SP and the
        # source has to be the same one that built the model: mixing them leaves
        # the fixing misaligned (measured in gtap7_3x3 pure ifSUB=1, codes
        # {base:1, check:0, shock:0}).
        #
        # It is marked EXPLICITLY instead of letting the driver infer it from the
        # missing attribute: an implicit default makes any new model inherit the
        # monolith by oversight, which is just what F3 removes.
        m._sp_source = "monolith"

        return m

    def build_vars(self, m: ConcreteModel) -> ConcreteModel:
        """Reflect every Var family from the single-period model, adding a t dimension.

        For each Var v in the single-period model:
          - Indexed Var:   new index = (*original_key, t)  for each t in PERIODS
          - Scalar Var:    new index = (t,)                for each t in PERIODS

        Init: all periods get the single-period benchmark value (base=check=shock).
        The within/domain is preserved from the single-period VarData.

        Returns the SP it read (without modifying it), so that the caller passes it
        to ``build_equations_all_periods(m, sp=...)`` and another one is not built.
        """
        from pyomo.environ import NonNegativeReals, Var

        # Temporary single-period model to read the Var families from.
        # build_model() runs apply_production_scaling + align_xi_xaa_post_scaling,
        # so the reflected inits are the post-scaling values consistent with the
        # benchmark, which are the ones the solver uses as warm start.
        sp_model = self._build_sp()

        periods = list(PERIODS)

        for v in sp_model.component_objects(Var, active=True):
            name = v.name

            # Determine domain from first VarData element
            first_key = next(iter(v)) if v.is_indexed() else None
            first_data = v[first_key] if v.is_indexed() else v[None]
            try:
                domain = first_data.domain
            except Exception:
                domain = NonNegativeReals

            if v.is_indexed():
                # Build explicit list of (orig_key..., t) tuples
                new_index = [(*_astuple(k), t) for k in v.index_set() for t in periods]

                # Capture values from single-period: key → float
                sp_vals = {}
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
                # Scalar Var → indexed by t only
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
        return sp_model

    def build_equations_intra(self, m: ConcreteModel, period: str) -> None:
        """Replicate all single-period Constraint families onto m, indexed by (orig_key..., period).

        Strategy: build a fresh single-period model, then for each Constraint family,
        substitute every sp_var[k] reference in the body with m_var[(*k, period)]
        using ExpressionReplacementVisitor's substitute dict (keyed by id).

        The resulting constraints on m are named identically to the single-period ones
        (e.g. eq_facty) but indexed by (original_key..., period), so
        m.eq_facty["USA", "base"] holds the same algebraic body as sp.eq_facty["USA"]
        evaluated at the multi-period vars for t=base.
        """
        from pyomo.core.expr.visitor import ExpressionReplacementVisitor
        from pyomo.environ import Constraint, Param, Var
        from pyomo.environ import value as _pyo_value

        # Build a fresh single-period model to get its Constraints and Vars.
        sp = self._build_sp()

        # Build substitute dict: id(sp_var[k]) -> m_var[(*k, period)]
        # for every VarData in the single-period model.
        substitute: dict = {}
        for v in sp.component_objects(Var, active=True):
            vname = v.name
            mp_var = getattr(m, vname)
            if v.is_indexed():
                for k in v.index_set():
                    sp_vd = v[k]
                    kt = (*_astuple(k), period)
                    substitute[id(sp_vd)] = mp_var[kt]
            else:
                # scalar Var — sp uses v[None], mp is indexed by (period,)
                sp_vd = v[None]
                substitute[id(sp_vd)] = mp_var[(period,)]

        # Also substitute every MUTABLE ParamData of the single-period model by its
        # numeric VALUE.  Non-mutable Params are already baked into the constraint
        # bodies as numeric literals, but mutable ones (e.g. aus, betap, betag, phip,
        # fctts, fcttx, the ytax/yc/yg/rsav coefficients) survive as live references
        # to the throwaway `sp` model.  When `sp` is garbage-collected those become
        # `[Unattached ParamData]` in the replicated bodies and evaluate to garbage,
        # corrupting the multi-period solve (regions with small values — e.g. EGY in
        # 3x4 — are hit hardest).  Replacing them with their constant value makes the
        # replicated equations self-contained, matching how non-mutable Params and
        # the value(...)-evaluated coefficients (rorflex, depr) already behave.
        for prm in sp.component_objects(Param, active=True):
            if not prm.mutable:
                continue
            for k in prm:
                with contextlib.suppress(Exception):
                    substitute[id(prm[k])] = float(_pyo_value(prm[k]))

        visitor = ExpressionReplacementVisitor(substitute=substitute)

        def _make_rule(data_dict):
            def _rule(_m, *key):
                orig_key = key[:-1]  # strip trailing period
                orig_key = orig_key[0] if len(orig_key) == 1 else orig_key
                body, lb, ub = data_dict[orig_key]
                if lb is not None and ub is not None and lb == ub:
                    # equality constraint: body == value
                    return body == lb
                if lb is not None and ub is not None:
                    # ranged constraint — return (lb, body, ub) tuple
                    return (lb, body, ub)
                if lb is not None:
                    return body >= lb
                if ub is not None:
                    return body <= ub
                return Constraint.Skip

            return _rule

        def _make_scalar_rule(body, lb, ub):
            def _rule(_m, t):
                if lb is not None and ub is not None and lb == ub:
                    return body == lb
                if lb is not None and ub is not None:
                    return (lb, body, ub)
                if lb is not None:
                    return body >= lb
                if ub is not None:
                    return body <= ub
                return Constraint.Skip

            return _rule

        for con in sp.component_objects(Constraint, active=True):
            cname = con.name
            if con.is_indexed():
                # Build explicit index list: (orig_key..., period) for each key
                new_index = [(*_astuple(k), period) for k in con]

                # Capture (body, lower, upper) per original key to avoid closure issues
                con_data: dict = {}
                for k in con:
                    cd = con[k]
                    new_body = visitor.walk_expression(cd.body)
                    con_data[k] = (new_body, cd.lower, cd.upper)

                # If this constraint family already exists on m (from a prior period),
                # MERGE: delete the old component and rebuild with a combined index set.
                existing = m.find_component(cname)
                if existing is not None and hasattr(existing, "index_set"):
                    # Collect existing (index_key → (body,lb,ub)) from the live component.
                    # existing.index_set() returns the combined index from all prior periods.
                    merged_index = list(existing.index_set())
                    merged_data: dict = {}
                    # Re-use the live ConstraintData bodies from prior periods.
                    for ei in merged_index:
                        cd_e = existing[ei]
                        # Store the raw expression body and bounds as-is (already Pyomo exprs).
                        merged_data[ei] = (cd_e.body, cd_e.lower, cd_e.upper)
                    # Append new period entries.
                    for ni, data_tuple in zip(
                        new_index, [con_data[k] for k in con], strict=False
                    ):
                        merged_index.append(ni)
                        merged_data[ni] = data_tuple

                    m.del_component(existing)

                    def _make_merged_rule(d):
                        def _rule(_m, *key):
                            # Try tuple key first, then scalar, then (key[0],) for
                            # scalar constraints whose merged data uses tuple keys.
                            lookup = key if len(key) > 1 else key[0]
                            if lookup not in d:
                                # scalar constraint stored as (period,)
                                lookup = (key[0],) if len(key) == 1 else key
                            body, lb, ub = d[lookup]
                            if lb is not None and ub is not None and lb == ub:
                                return body == lb
                            if lb is not None and ub is not None:
                                return (lb, body, ub)
                            if lb is not None:
                                return body >= lb
                            if ub is not None:
                                return body <= ub
                            return Constraint.Skip

                        return _rule

                    setattr(
                        m,
                        cname,
                        Constraint(merged_index, rule=_make_merged_rule(merged_data)),
                    )
                else:
                    setattr(m, cname, Constraint(new_index, rule=_make_rule(con_data)))
            else:
                # Scalar constraint — key is None in sp; mp gets key (period,)
                cd = con[None]
                new_body = visitor.walk_expression(cd.body)
                lb, ub = cd.lower, cd.upper

                # If this scalar constraint family already exists on m, merge periods.
                existing = m.find_component(cname)
                if existing is not None and hasattr(existing, "index_set"):
                    merged_index = list(existing.index_set())
                    merged_data_s: dict = {}
                    for ei in merged_index:
                        cd_e = existing[ei]
                        merged_data_s[ei] = (cd_e.body, cd_e.lower, cd_e.upper)
                    ni_s = (period,)
                    merged_index.append(ni_s)
                    merged_data_s[ni_s] = (new_body, lb, ub)
                    m.del_component(existing)
                    setattr(
                        m,
                        cname,
                        Constraint(merged_index, rule=_make_merged_rule(merged_data_s)),
                    )
                else:
                    setattr(
                        m,
                        cname,
                        Constraint(
                            [(period,)], rule=_make_scalar_rule(new_body, lb, ub)
                        ),
                    )

    def build_equations_all_periods(
        self,
        m: ConcreteModel,
        periods: tuple[str, ...] = PERIODS,
        sp: ConcreteModel | None = None,
    ) -> None:
        """Build all intra-period Constraint families for ALL periods in one pass.

        Equivalent to calling build_equations_intra(m, period) for each period,
        but builds the single-period reference model ONCE (was: once per period)
        and creates each Constraint family ONCE over the full (orig_key..., period)
        index — no del_component / re-merge. Produces a byte-identical model (same
        active constraints, same bodies) at a fraction of the build cost.

        ``sp``: the SP that ``build_vars`` returned, if the caller has it. That way
        the Var and the rows come from the SAME SP and one less is built (20x41:
        ~8 % of the time, profile 2026-10-14). Without it, a fresh one is built as
        before.
        """
        from pyomo.core.expr.visitor import ExpressionReplacementVisitor
        from pyomo.environ import Constraint, Param, Var
        from pyomo.environ import value as _pyo_value

        # Reference single-period model — built ONCE (was: once per period).
        if sp is None:
            sp = self._build_sp()

        # Macro instances shared by several SP rows (see build_block_single_period):
        # they are copied once per period, not once per row.
        shared = getattr(sp, "_ifsub_shared", None) or {}

        # Per-period substitute dicts: id(sp_var[k]) -> m_var[(*k, period)].
        # Mutable Params are replaced by their float value (see build_equations_intra
        # for why: otherwise they dangle to the throwaway sp model once it is GC'd).
        substitutes: dict = {}
        for period in periods:
            sub: dict = {}
            for v in sp.component_objects(Var, active=True):
                mp_var = getattr(m, v.name)
                if v.is_indexed():
                    for k in v.index_set():
                        sub[id(v[k])] = mp_var[(*_astuple(k), period)]
                else:
                    sub[id(v[None])] = mp_var[(period,)]
            for prm in sp.component_objects(Param, active=True):
                if not prm.mutable:
                    continue
                for k in prm:
                    with contextlib.suppress(Exception):
                        sub[id(prm[k])] = float(_pyo_value(prm[k]))
            substitutes[period] = _SharedCopies(sub, shared)

        def _emit(body, lb, ub):
            if lb is not None and ub is not None and lb == ub:
                return body == lb
            if lb is not None and ub is not None:
                return (lb, body, ub)
            if lb is not None:
                return body >= lb
            if ub is not None:
                return body <= ub
            return Constraint.Skip

        for con in sp.component_objects(Constraint, active=True):
            cname = con.name
            data: dict = {}
            index: list = []
            if con.is_indexed():
                for period in periods:
                    visitor = ExpressionReplacementVisitor(
                        substitute=substitutes[period]
                    )
                    for k in con:
                        cd = con[k]
                        full_key = (*_astuple(k), period)
                        data[full_key] = (
                            visitor.walk_expression(cd.body),
                            cd.lower,
                            cd.upper,
                        )
                        index.append(full_key)
            else:
                cd = con[None]
                for period in periods:
                    visitor = ExpressionReplacementVisitor(
                        substitute=substitutes[period]
                    )
                    full_key = (period,)
                    data[full_key] = (
                        visitor.walk_expression(cd.body),
                        cd.lower,
                        cd.upper,
                    )
                    index.append(full_key)

            def _make_rule(d):
                def _rule(_m, *key):
                    body, lb, ub = d[key if len(key) > 1 else (key[0],)]
                    return _emit(body, lb, ub)

                return _rule

            setattr(m, cname, Constraint(index, rule=_make_rule(data)))

    def build_equations_fisher(self, m: ConcreteModel) -> None:
        """Inter-temporal Fisher GDP index as Jacobian rows.

        Declares eq_rgdpmp[r,t] and eq_pgdpmp[r,t] with cross-period prices×quantities.
        Also re-declares eq_pabs[r,t], eq_pfact[r,t], eq_pwfact[t] as cross-period rows
        so that check/shock periods reference live base-period Vars (m.pa/xaa/pf/xf['base'])
        rather than construction-time float constants.
        These replace the reflected (intra-period) versions created by build_equations_intra,
        which used snapshot constants rather than live Vars from another period.

        Fisher cross-product:
          mqgdp(tp,tq,r) = Σ_{i,fd} pa[r,i,fd,tp]·xaa[r,i,fd,tq]
                         + Σ_{i,rp}( pefob[r,i,rp,tp]·xw[r,i,rp,tq]
                                    − pmcif[rp,i,r,tp]·xw[rp,i,r,tq] )
        fd = {hhd, gov, inv, tmg}  — MUST include tmg (verified: reproduces GAMS exactly)

        eq_rgdpmp[r,base]:  rgdpmp[r,base] == gdpmp[r,base]          (anchor)
        eq_rgdpmp[r,t≠base]: rgdpmp[r,t] == rgdpmp[r,base]
                              · sqrt( (gdpmp[r,t]/gdpmp[r,base]) · (mqgdp(base,t,r)/mqgdp(t,base,r)) )
          with smooth positive guard on the sqrt argument.

        eq_pgdpmp[r,t]:  pgdpmp[r,t] · rgdpmp[r,t] == gdpmp[r,t]

        eq_pabs[r,t≠base]:  pabs[r,t] == pabs[r,base]
                             · sqrt( mqabs(t,base,r)/mqabs(base,base,r)
                                   * mqabs(t,t,r)/(mqabs(base,t,r)+ε) )
          with mqabs(tp,tq,r) = Σ_{i,fd} pa[r,i,fd,tp] · xaa[r,i,fd,tq]

        eq_pfact[r,t≠base]:  pfact[r,t] == sqrt( mqfactr(t,base,r)/(mqfactr(base,base,r)+ε)
                                                * mqfactr(t,t,r)/(mqfactr(base,t,r)+ε) )
          with mqfactr(tp,tq,r) = Σ_{f,a} pf[r,f,a,tp] · xf[r,f,a,tq] / xscale[r,a]

        eq_pwfact[t≠base]:  pwfact[t] == sqrt( mqfactw(t,base)/(mqfactw(base,base)+ε)
                                              * mqfactw(t,t)/(mqfactw(base,t)+ε) )
          with mqfactw(tp,tq) = Σ_{r,f,a} pf[r,f,a,tp] · xf[r,f,a,tq] / xscale[r,a]
        """
        from pyomo.environ import Constraint, Reals, Var
        from pyomo.environ import sqrt as _pyo_sqrt
        from pyomo.environ import value as _pv

        from .gtap_model_equations import (
            GTAP_GOVERNMENT_AGENT as G,
        )
        from .gtap_model_equations import (
            GTAP_HOUSEHOLD_AGENT as H,
        )
        from .gtap_model_equations import (
            GTAP_INVESTMENT_AGENT as I,
        )
        from .gtap_model_equations import (
            GTAP_MARGIN_AGENT as MG,
        )

        fd = (H, G, I, MG)

        # ── Naming the wide cross-period sums ────────────────────────────────
        # Each Fisher row below divides one wide sum by another and takes a square
        # root. Inlined, that makes ONE row whose second derivative couples every
        # variable of either sum with every other — the row's Hessian grows as the
        # SQUARE of its width. Measured before this change: eq_pwfact carried 30,625
        # nnz at 5x5 and 233,289 at 10x7 (40.6% of the entire Hessian in one row),
        # against 462 for the same sum named by the block's own auxiliaries. At 20x41
        # the Hessian reached 247,390,965 nnz and IPOPT died on 21 GB.
        #
        # Naming each sum with a variable and its defining row leaves the wide part
        # bilinear (Hessian linear in width) and the square root over four scalars.
        # This is the same split blocks/gtap/closure.py already applies to the
        # intra-period rows — whose auxiliaries this method used to delete along with
        # the rows that consumed them.
        #
        # Seeded at the value of the sum they stand for, NOT at 1.0: the solve is
        # warm-started from the benchmark, and an auxiliary left at 1.0 would start
        # its own row thousands away from feasible and drag the solver off the seeded
        # point. Evaluation may fail while vars are uninitialized; 1.0 is the fallback.
        # INDEXED BY PERIOD, not scalar. The driver solves one period at a time and
        # selects rows and columns with `idx[-1] == active_period` (see
        # the period steps). A scalar aggregate matches no period, so its
        # defining row would never enter the system PATH solves — leaving the Fisher
        # row reading a stale aggregate (measured: residual 157 on the defining row
        # after a solve, and 0.16 on eq_rgdpmp).
        #
        # Each aggregate is created on demand as a Var indexed by (*labels, period),
        # where the period of a cross sum is the non-base one: mqgdp(base,check)
        # belongs to solving `check`. The three crosses that share a period —
        # (t,base), (base,t), (t,t) — are distinguished by the `slot` suffix, and
        # (base,base) is the base-period anchor.
        _agg_vars: dict[str, Var] = {}
        _agg_defs: dict[str, dict] = {}
        # The non-period part of each aggregate's index: per-region for the
        # GDP/absorption/regional-factor sums, empty for the world factor sum.
        _regions = list(m.r)
        _rest_keys = {
            "gdp": [(r,) for r in _regions],
            "abs": [(r,) for r in _regions],
            "factr": [(r,) for r in _regions],
            "factw": [()],
        }

        def _named(prefix: str, tp: str, tq: str, rest: tuple, expr):
            """Return the entry of a period-indexed Var standing for `expr`."""
            slot = ("b" if tp == "base" else "s") + ("b" if tq == "base" else "s")
            name = f"mq_{prefix}_{slot}"
            t_own = tp if tp != "base" else (tq if tq != "base" else "base")
            idx = (*rest, t_own)
            var = _agg_vars.get(name)
            if var is None:
                # Index over exactly the (rest..., period) entries this aggregate can
                # take — never a superset. An entry without a defining row would be a
                # free column, and fixing it does not help: the period step
                # freeze_inactive UNFIXES everything in the period it is about
                # to solve, so the orphan comes back as an unmatched free variable and
                # PATH stalls (measured: 7 unmatched, shock code=0 on every altertax
                # dataset). A (base,base) cross belongs to the base period only.
                periods = (
                    ["base"] if slot == "bb" else [tt for tt in m.t if tt != "base"]
                )
                keys = [(*rr, tt) for rr in _rest_keys[prefix] for tt in periods]
                var = Var(keys, domain=Reals, initialize=1.0)
                setattr(m, name, var)
                _agg_vars[name] = var
            try:
                var[idx].set_value(float(_pv(expr)))
            except (ValueError, TypeError, AttributeError, KeyError):
                pass
            _agg_defs.setdefault(name, {})[idx] = expr
            return var[idx]

        # GAMS mqgdp (model.gms 1306) values trade at M_PEFOB / M_PMCIF. Under ifSUB
        # the pefob / pmcif report Vars are frozen inside the solve, so the macros are
        # expanded to the live pe / ptmg / lambdamg (family.cross_period, same constants).
        _if_sub = bool(getattr(self.closure, "if_sub", False))
        if _if_sub:
            from equilibria.family.cross_period import _ifsub_params

            _ip = _ifsub_params(self.params)
            _pos_r = {e: n for n, e in enumerate(m.r)}
            _pos_i = {e: n for n, e in enumerate(m.i)}
            _ms = list(self.sets.m)

            def _ip_at(name, *k):
                doms, arr = _ip[name]
                pos = [
                    _pos_r[x]
                    if d in ("r", "rp")
                    else _pos_i[x]
                    if d == "i"
                    else _ms.index(x)
                    for d, x in zip(doms, k, strict=True)
                ]
                return float(arr[tuple(pos)])

        def _m_pefob(e, c, d, t):
            return _ip_at("efac", e, c, d) * m.pe[e, c, d, t]

        def _m_pmcif(e, c, d, t):
            pwmg = sum(
                _ip_at("amgm", mm, e, c, d)
                * m.ptmg[mm, t]
                / (m.lambdamg[mm, e, c, d, t] + 1e-12)
                for mm in _ms
            )
            return _m_pefob(e, c, d, t) + pwmg * _ip_at("tmarg", e, c, d)

        def _mqgdp(tp: str, tq: str, r: str):
            """Fisher cross-product of absorption + net exports."""
            # Final-demand absorption: Σ_{i,fd} pa[r,i,fd,tp] · xaa[r,i,fd,tq]
            ab = sum(m.pa[r, i, a, tp] * m.xaa[r, i, a, tq] for i in m.i for a in fd)
            # Net export value: Σ_{i,rp} ( pefob[r,i,rp,tp]·xw[r,i,rp,tq]
            #                              − pmcif[rp,i,r,tp]·xw[rp,i,r,tq] )
            if _if_sub:
                tr = sum(
                    _m_pefob(r, i, rp, tp) * m.xw[r, i, rp, tq]
                    - _m_pmcif(rp, i, r, tp) * m.xw[rp, i, r, tq]
                    for i in m.i
                    for rp in m.r
                )
            else:
                tr = sum(
                    m.pefob[r, i, rp, tp] * m.xw[r, i, rp, tq]
                    - m.pmcif[rp, i, r, tp] * m.xw[rp, i, r, tq]
                    for i in m.i
                    for rp in m.r
                )
            return ab + tr

        # Remove intra-period eq_rgdpmp / eq_pgdpmp (created by build_equations_intra)
        # so we don't have duplicate bindings on rgdpmp/pgdpmp.
        for cname in ("eq_rgdpmp", "eq_pgdpmp"):
            comp = getattr(m, cname, None)
            if comp is not None:
                m.del_component(comp)

        def _rgdpmp_rule(_m, r, t):
            if t == "base":
                # At benchmark, real GDP equals nominal GDP (pgdpmp=1 by construction).
                return m.rgdpmp[r, "base"] == m.gdpmp[r, "base"]
            # Fisher chain-volume index relative to base:
            #   rgdpmp[t] = rgdpmp[base] · √( (gdpmp[t]/gdpmp[base]) · (mqgdp(base,t)/mqgdp(t,base)) )
            # Smooth positive guard on the sqrt argument to keep PATH evaluable during
            # iterations where the trade balance might transiently go negative:
            #   arg_pos = (arg + √(arg²+ε))/2  →  ≈ arg for arg≫√ε, ≈ 0⁺ for arg≤0, C¹-smooth.
            _mq_base_t = _named("gdp", "base", t, (r,), _mqgdp("base", t, r))
            _mq_t_base = _named("gdp", t, "base", (r,), _mqgdp(t, "base", r))
            _arg = (m.gdpmp[r, t] / m.gdpmp[r, "base"]) * (
                _mq_base_t / (_mq_t_base + 1e-12)
            )
            _arg_pos = (_arg + _pyo_sqrt(_arg * _arg + 1e-8)) * 0.5
            return m.rgdpmp[r, t] == m.rgdpmp[r, "base"] * _pyo_sqrt(_arg_pos + 1e-12)

        # Use the full (r, t) index set — all regions × all periods
        all_rt = [(r, t) for r in m.r for t in m.t]
        m.eq_rgdpmp = Constraint(all_rt, rule=_rgdpmp_rule)

        def _pgdpmp_rule(_m, r, t):
            return m.pgdpmp[r, t] * m.rgdpmp[r, t] == m.gdpmp[r, t]

        m.eq_pgdpmp = Constraint(all_rt, rule=_pgdpmp_rule)

        # ── cross-period Fisher rows for pabs, pfact, pwfact ─────────────────────
        # xscale is a time-invariant Param (production scaling) that is NOT
        # reflected as a Var in the multi-period model, so it must be read
        # separately.
        #
        # Before, this built a WHOLE single-period model and threw it away
        # (`del _sp_tmp`) only to read this Param.  Through the monolith that SP is
        # 3.4M cells in 20x41, and while it is built the monolith is a runtime
        # dependency (F3).
        #
        # `xscale_data` derives it from the params, with no model.  Measured
        # identical cell by cell: 104 cells in gtap7_3x3 / 5x5 / 10x7, difference
        # exactly 0.0.
        from equilibria.blocks.gtap._derived_params import xscale_data

        _xs = xscale_data(self.params, self.sets)
        xscale_floats: dict = {}
        for r in self.sets.r:
            for a in self.sets.a:
                try:
                    xscale_floats[(r, a)] = max(float(_xs[(r, a)]), 1e-12)
                except (KeyError, TypeError, ValueError):
                    xscale_floats[(r, a)] = 1.0
        # Stash the (r,a) xscale floats on m so diagnostic seeders (seed_and_solve's
        # derived-var cascade) can recover the SAME scaling the baked equation bodies
        # use — the MP model has no `xscale` component (it's a literal in each body),
        # so `m.xscale[...]` AttributeErrors and the cascade silently skips `xd`,
        # leaving it at init and fabricating a phantom eq_xd_agg residual.
        m._xscale_floats = dict(xscale_floats)

        def _mqabs_cross(tp: str, tq: str, r: str):
            """Absorption Fisher cross: Σ_{i,fd} pa[r,i,fd,tp] · xaa[r,i,fd,tq]."""
            return sum(m.pa[r, i, a, tp] * m.xaa[r, i, a, tq] for i in m.i for a in fd)

        def _mqfactr_cross(tp: str, tq: str, r: str):
            """Per-region factor Fisher cross: Σ_{f,a} pf[r,f,a,tp]·xf[r,f,a,tq]/xscale[r,a]."""
            return sum(
                m.pf[r, f, a, tp] * m.xf[r, f, a, tq] / xscale_floats.get((r, a), 1.0)
                for f in m.f
                for a in m.a
                if xscale_floats.get((r, a), 0.0) > 1e-12
            )

        def _mqfactw_cross(tp: str, tq: str):
            """World factor Fisher cross: Σ_{r,f,a} pf[r,f,a,tp]·xf[r,f,a,tq]/xscale[r,a]."""
            return sum(
                m.pf[r, f, a, tp] * m.xf[r, f, a, tq] / xscale_floats.get((r, a), 1.0)
                for r in m.r
                for f in m.f
                for a in m.a
                if xscale_floats.get((r, a), 0.0) > 1e-12
            )

        # Delete intra-period eq_pabs / eq_pfact / eq_pwfact.
        # (After 3 calls to build_equations_intra each overwrites the previous, so only
        # the 'shock' entries remain — but we delete them all to avoid any duplicate binding.)
        # eq_mfr_*/eq_mfw_* are the auxiliary aggregates with which the BLOCKS model
        # splits the wide sum of ITS intra-period eq_pfact/eq_pwfact
        # (closure.py:216-341; the monolith inlines those sums and does not declare
        # them, so here they are None).
        #
        # They are EXACT DUPLICATES of the mq_factr_*/mq_factw_* that the
        # cross-period version below declares: same sum, same width (151 vars), same
        # period. Measured in gtap7_15x10 shock: mq_factr_ss[USA]=16.014072 with
        # residual 0, and mfr_ss[USA]=15.605181 with residual 0.409 -- the same
        # aggregate, one well seeded and the other with the old seed. Blocks emitted
        # 66 aggregate rows where the monolith emits 33.
        #
        # WHY IT BREAKS (measured, not deduced): the 33 extra rows leave the system
        # OVERDETERMINED, and `deactivate_zero_unique_var_eqs` squares it by
        # deactivating a REAL equation -- measured: `eq_xseq[USA,VegFruit]` in check
        # and shock, the physical supply balance xs == xds + xet.
        # _closure_patches.py:437 itself warns that dropping eq_xseq "breaks the
        # physical balance and lands a spurious root": that is exactly what happened
        # (pf/pft[USA,*] at the floor 1e-3).
        #
        # So: the redundant definition does NOT move the equilibrium by itself (it
        # could not: it defines a variable nothing consumes). What moves it is the
        # equation that the squaring SACRIFICES to compensate. Seeding the
        # aggregates consistently fixes nothing -- it was measured, pft stays at
        # 0.001.
        for cname in (
            "eq_pabs",
            "eq_pfact",
            "eq_pwfact",
            "eq_mfr_bs",
            "eq_mfr_sb",
            "eq_mfr_ss",
            "eq_mfw_bs",
            "eq_mfw_sb",
            "eq_mfw_ss",
        ):
            comp = getattr(m, cname, None)
            if comp is not None:
                m.del_component(comp)

        # Deleting the row leaves the Var with no equation to determine it: an ORPHAN
        # COLUMN, which changes the system the same as the row (see the 2026-07 case
        # with pfa/pfy under ifSUB). The Var is DELETED, not fixed: fixing it at the
        # seed value freezes it at an obsolete sum, and these aggregates are DEFINED
        # sums -- `refresh_fisher_aggregates` exists precisely because a stale value
        # here leaves a residual in the Fisher rows (measured before: the shock
        # stalls in PATH code=0). Since nothing consumes them, the right thing is
        # that they disappear.
        for _vname in ("mfr_bs", "mfr_sb", "mfr_ss", "mfw_bs", "mfw_sb", "mfw_ss"):
            _vcomp = getattr(m, _vname, None)
            if _vcomp is not None:
                m.del_component(_vcomp)

        # ── Base-period anchors for price indices ────────────────────────────
        # At the benchmark (base period) all price indices equal 1.0 by construction.
        # Without explicit pinning equations, pabs[r,'base'], pfact[r,'base'], and
        # pwfact['base'] are unconstrained free variables (their intra-period equations
        # were deleted above and the Fisher cross-period rows only cover non-base t).
        # These anchors (a) remove the 3+3+1=7 unmatched free-DOF gaps and (b) give
        # Hopcroft-Karp the missing adjacency entries to achieve a full matching.
        # Mirroring GAMS: pabs.fx(r,'base')=1, pfact.fx(r,'base')=1, pwfact.fx('base')=1.
        # Index base anchors with (r, 'base') / ('base',) so that
        # the freeze_inactive period step can deactivate them when base is frozen
        # (the deactivator checks idx[-1] in PERIODS and skips non-base solves).
        _base_rt = [(r, "base") for r in m.r]
        m.eq_pabs_base = Constraint(
            _base_rt,
            rule=lambda _m, r, t: _m.pabs[r, t] == 1.0,
        )
        m.eq_pfact_base = Constraint(
            _base_rt,
            rule=lambda _m, r, t: _m.pfact[r, t] == 1.0,
        )
        # FIX A: anchor pwfact['base'] == 1.0 by FIXING the Var rather than adding a
        # Constraint.  eq_pnum[('base',)] already binds  pnum['base'] == pwfact['base'],
        # and apply_closure fixes pnum['base'] = 1.0, so an additional Constraint
        # eq_pwfact_base would create a duplicate binding (over-determination by 1 row).
        # A Var fix eliminates the DOF without adding an active equation row.
        with contextlib.suppress(KeyError, AttributeError):
            m.pwfact["base"].fix(1.0)

        def _pabs_rule(_m, r, t):
            # Cross-period Fisher absorption price index:
            #   pabs[r,t] = pabs[r,base] · sqrt( (mqabs(t,base)/mqabs(base,base))
            #                                   · (mqabs(t,t)   /mqabs(base,t)) )
            mq_bb = _named("abs", "base", "base", (r,), _mqabs_cross("base", "base", r))
            mq_tb = _named("abs", t, "base", (r,), _mqabs_cross(t, "base", r))
            mq_tt = _named("abs", t, t, (r,), _mqabs_cross(t, t, r))
            mq_bt = _named("abs", "base", t, (r,), _mqabs_cross("base", t, r))
            _arg = (mq_tb / (mq_bb + 1e-12)) * (mq_tt / (mq_bt + 1e-12))
            _arg_pos = (_arg + _pyo_sqrt(_arg * _arg + 1e-8)) * 0.5
            return m.pabs[r, t] == m.pabs[r, "base"] * _pyo_sqrt(_arg_pos + 1e-12)

        non_base_rt = [(r, t) for r in m.r for t in m.t if t != "base"]
        m.eq_pabs = Constraint(non_base_rt, rule=_pabs_rule)

        def _pfact_rule(_m, r, t):
            # Cross-period Fisher regional factor price index:
            #   pfact[r,t] = sqrt( (mqfactr(t,base,r)/mqfactr(base,base,r))
            #                    · (mqfactr(t,t,r)   /mqfactr(base,t,r)) )
            # With pfact[r,base]=1 (benchmark normalization), same form as GAMS pfacteq
            # but with live base-period pf/xf Vars replacing the frozen pf0/xf0 Params.
            m_bb = _named(
                "factr", "base", "base", (r,), _mqfactr_cross("base", "base", r)
            )
            m_sb = _named("factr", t, "base", (r,), _mqfactr_cross(t, "base", r))
            m_ss = _named("factr", t, t, (r,), _mqfactr_cross(t, t, r))
            m_bs = _named("factr", "base", t, (r,), _mqfactr_cross("base", t, r))
            _arg = (m_sb / (m_bb + 1e-12)) * (m_ss / (m_bs + 1e-12))
            _arg_pos = (_arg + _pyo_sqrt(_arg * _arg + 1e-8)) * 0.5
            return m.pfact[r, t] == _pyo_sqrt(_arg_pos + 1e-12)

        m.eq_pfact = Constraint(non_base_rt, rule=_pfact_rule)

        def _pwfact_rule(_m, t):
            # Cross-period Fisher world factor price index:
            #   pwfact[t] = sqrt( (mqfactw(t,base)/mqfactw(base,base))
            #                   · (mqfactw(t,t)   /mqfactw(base,t)) )
            m_bb = _named("factw", "base", "base", (), _mqfactw_cross("base", "base"))
            m_sb = _named("factw", t, "base", (), _mqfactw_cross(t, "base"))
            m_ss = _named("factw", t, t, (), _mqfactw_cross(t, t))
            m_bs = _named("factw", "base", t, (), _mqfactw_cross("base", t))
            _arg = (m_sb / (m_bb + 1e-12)) * (m_ss / (m_bs + 1e-12))
            _arg_pos = (_arg + _pyo_sqrt(_arg * _arg + 1e-8)) * 0.5
            return m.pwfact[t] == _pyo_sqrt(_arg_pos + 1e-12)

        non_base_t = [t for t in m.t if t != "base"]
        m.eq_pwfact = Constraint(non_base_t, rule=_pwfact_rule)

        # ── chiSave as a Tornqvist index across periods ─────────────────────────
        # gtapv7.tab E_psave: chiSave^ = sum_s [(NETINV(s) - SAVE(s))/GLOBINV]*pinv(s)^,
        # with the weights of the UPDATED data (a Divisia index that Gragg integrates).
        # The intra-period row (chiSave = sum invwgt*pi / sum savwgt*pi) keeps the base
        # weights fixed and falls short when the shock moves the split of investment:
        # TBL45A psave/pinv -0,218 % against GEMPACK's -0,250 %. Averaging the weights of
        # base and t (Tornqvist) gives -0,249 %. The base row keeps the intra form.
        from pyomo.environ import exp as _pyo_exp
        from pyomo.environ import log as _pyo_log

        from equilibria.blocks.gtap._derived_params import demand_income_params

        _di = demand_income_params(
            self.params, self.sets, residual_region=self.residual_region
        )
        _depr = {r: float(_di["depr"].get((r,), 0.0)) for r in _regions}
        _invwgt = {r: float(_di["invwgt"].get((r,), 0.0)) for r in _regions}
        _savwgt = {r: float(_di["savwgt"].get((r,), 0.0)) for r in _regions}

        def _shares(t: str):
            netinv = {
                r: m.pi[r, t] * (m.xiagg[r, t] - _depr[r] * m.kstock[r, t])
                for r in _regions
            }
            inv_tot = sum(netinv.values())
            sav_tot = sum(m.rsav[r, t] for r in _regions)
            return (
                {r: netinv[r] / inv_tot for r in _regions},
                {r: m.rsav[r, t] / sav_tot for r in _regions},
            )

        if getattr(m, "eq_chisave", None) is not None:
            m.del_component(m.eq_chisave)

        def _chisave_rule(_m, t):
            if t == "base":
                numer = sum(_invwgt[r] * m.pi[r, t] for r in _regions)
                denom = sum(_savwgt[r] * m.pi[r, t] for r in _regions)
                # Same row the reflection wrote (lhs - rhs == 0), byte for byte.
                return m.chiSave[t] * denom - numer == 0
            wi0, ws0 = _shares("base")
            wi1, ws1 = _shares(t)
            dlog = sum(
                0.5
                * (wi0[r] + wi1[r] - ws0[r] - ws1[r])
                * _pyo_log(m.pi[r, t] / m.pi[r, "base"])
                for r in _regions
            )
            return m.chiSave[t] == m.chiSave["base"] * _pyo_exp(dlog)

        m.eq_chisave = Constraint(list(m.t), rule=_chisave_rule)

        # Defining rows for the named aggregates, created once every Fisher rule above
        # has registered the expression each entry stands for. Only the entries actually
        # referenced get a row; the rest of the Var stays free and unconstrained, so it
        # is fixed to keep the system square.
        for _name, _defs in _agg_defs.items():
            _var = _agg_vars[_name]

            def _agg_rule(_m, *idx, _d=_defs, _v=_var):
                return _v[tuple(idx)] == _d[tuple(idx)]

            setattr(m, "eq_" + _name, Constraint(_var.index_set(), rule=_agg_rule))
            # Every entry carries its own row — the system stays square with no fixing.
            assert len(_defs) == len(_var), (
                f"{_name}: {len(_var)} entries but {len(_defs)} defining rows; "
                "an entry without a row is a free column the driver will unfix"
            )

        # Expose the aggregates so seeders can refresh them: they are DEFINED
        # variables, not independent ones, so any code that moves pf/xf/pa/xaa/
        # pefob/pmcif/xw must recompute them or the Fisher rows stop holding.
        m._fisher_aggregates = {n: (_agg_vars[n], d) for n, d in _agg_defs.items()}

    @staticmethod
    def refresh_fisher_aggregates(m: ConcreteModel) -> int:
        """Recompute the named Fisher aggregates from the vars they sum over.

        ``build_equations_fisher`` names each wide cross-period sum with a variable
        (see ``_named`` there) to keep the Fisher rows' Hessian linear in their width.
        Those variables are DEFINED by their own rows, so seeding pf/xf/pa/xaa/pefob/
        pmcif/xw without refreshing them leaves every Fisher row with a residual — the
        aggregate still holds the value the sum had at CONSTRUCTION time.

        Returns the number of aggregates refreshed.
        """
        from pyomo.environ import value as _v

        aggs = getattr(m, "_fisher_aggregates", None)
        if not aggs:
            return 0
        n = 0
        for _name, (var, defs) in aggs.items():
            for idx, expr in defs.items():
                try:
                    var[idx].set_value(float(_v(expr)))
                    n += 1
                except (ValueError, TypeError, AttributeError, KeyError):
                    continue
        return n

    def seed_all_periods(
        self, m: ConcreteModel, gdx_path
    ) -> dict[str, tuple[int, int]]:
        """Seed var[...,t] from a GAMS altertax GDX for t ∈ {base, check, shock}.

        Returns ``{t: (exported, placed)}``: the level cells the GDX holds for a
        Python Var with a time axis, and those that land on a cell of it (fixed or
        not; only unfixed ones take the value).

        Handles the GAMS → Python mapping:
          - Symbol aliases: xa→xaa, pa→pa, xw→xw, pefob→pefob, pmcif→pmcif, etc.
          - Prefix stripping on index keys: c_Food→Food, a_Food→Food (but hhd/gov/inv/tmg untouched)
          - Multi-period GDX has trailing 't' dimension matching PERIODS

        Only unfixed VarData entries are seeded (fixed vars keep their value).
        FileNotFoundError if ``gdx_path`` does not exist and RuntimeError if
        gdxdump cannot list it: an unseeded solve must not pass for a seeded one.
        """
        import csv as _csv
        import shutil as _shutil
        import subprocess
        from pathlib import Path as _Path

        gdx_path = _Path(gdx_path)
        if not gdx_path.is_file():
            raise FileNotFoundError(f"seed GDX not found: {gdx_path}")

        # It used to be a search of its own with GAMS 48 and Current by hand, and it
        # sorted the Windows versions as TEXT ("9" ahead of "53"). The shared
        # resolver does PATH -> installations, Current first and then version number
        # in descending order.
        from equilibria.babel.gdx.gdxdump import locate_gdxdump

        GDXDUMP = locate_gdxdump() or "gdxdump"
        T_LABELS = {"base", "check", "shock"}

        # GAMS symbol → Python Var name on m
        _ALIAS = {
            "xa": "xaa",
            "pp": "pp_rai",
            "p": "p_rai",
            "xd": "xda",  # GAMS xd(r,i,aa) → Python xda; without this the per-agent
            "xm": "xma",  # xd/xm map to Python's xd/xm AGGREGATE (r,i,t) → 4-key
            # seed KeyErrors silently → xda/xma stay at init (final-demand
            # agents ~17% off), fabricating a phantom eq_pdeq residual.
            # camelCase income vars: GAMS uses camelCase, Python snake/lowercase. Without
            # these the seed leaves them at init → phantom eq_ytaxind/eq_regy residuals
            # (ytax_ind 2.31 vs GAMS 2.674 = ytaxTot-dt).
            "ytaxInd": "ytax_ind",
            "factY": "facty",
            "phiP": "phip",
            "regY": "regy",
            # GAMS xg(r,t) is the AGGREGATE government real-expenditure scalar
            # (pg*xg=yg, ugeq: ug=aug*xg/pop) — Python's model.xg is the
            # DISAGGREGATED per-commodity government demand xg[r,i] (GAMS's
            # xa(r,i,gov,t) sourcing block), a different variable with a
            # different index shape. Without this alias, seeding would try
            # `getattr(m, "xg")` and hit the disaggregated Var with the wrong
            # index arity, silently skipping every (r,t) entry via the
            # try/except KeyError/TypeError catch-all — leaving xg_agg stuck
            # at its init value of 1.0 for every region.
            "xg": "xg_agg",
            # Add others as needed; most names are identical
        }

        def _strip(k: str) -> str:
            """Strip GAMS prefix a_/c_/f_/r_ from set elements."""
            if isinstance(k, str) and len(k) > 2 and k[1] == "_" and k[0] in "acfr":
                return k[2:]
            return k

        def _dump_sym(sym: str) -> dict:
            res = subprocess.run(
                [GDXDUMP, str(gdx_path), "Format=csv", f"Symb={sym}"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0 or not res.stdout.strip():
                return {}
            out: dict = {}
            reader = _csv.reader(res.stdout.splitlines())
            next(reader, None)
            for row in reader:
                if len(row) < 2:
                    continue
                *keys, val = row
                keys = tuple(k.strip('"') for k in keys)
                with contextlib.suppress(ValueError):
                    out[keys] = float(val)
            return out

        def _list_var_symbols() -> list:
            res = subprocess.run(
                [GDXDUMP, str(gdx_path), "Symbols"],
                capture_output=True,
                text=True,
                check=False,
            )
            if res.returncode != 0:
                raise RuntimeError(
                    f"gdxdump cannot read the seed GDX {gdx_path}: "
                    f"{(res.stderr or res.stdout).strip()[:200]}"
                )
            names = []
            for line in res.stdout.splitlines():
                parts = line.split()
                if len(parts) < 5 or parts[3] != "Var":
                    continue
                try:
                    if int(parts[4]) > 0:
                        names.append(parts[1])
                except ValueError:
                    pass
            return names

        counts = {t: [0, 0] for t in sorted(T_LABELS)}
        for gams_name in _list_var_symbols():
            py_name = _ALIAS.get(gams_name, gams_name)
            # Try to get the Var from m (case-sensitive, then lowercase)
            py_var = getattr(m, py_name, None) or getattr(m, py_name.lower(), None)
            if py_var is None:
                continue
            # Only seed indexed Vars that have a time axis
            if not hasattr(py_var, "index_set"):
                continue

            data = _dump_sym(gams_name)
            if not data:
                continue

            for gk, gval in data.items():
                # Last key must be a period label
                if not (gk and gk[-1] in T_LABELS):
                    continue
                t = gk[-1]
                counts[t][0] += 1
                # Strip prefixes from non-period keys
                stripped = tuple(_strip(x) for x in gk[:-1]) + (t,)
                try:
                    vd = py_var[stripped]
                    counts[t][1] += 1
                    if not vd.fixed:
                        vd.set_value(float(gval))
                except (KeyError, TypeError, ValueError):
                    pass

        # The named Fisher aggregates are defined by the vars just seeded, and the
        # seeding loop above only reaches indexed Vars with a time axis (they are
        # scalars). Without this they keep their construction-time value and every
        # Fisher row carries a residual at the GAMS point.
        self.refresh_fisher_aggregates(m)
        return {t: (e, n) for t, (e, n) in counts.items()}
