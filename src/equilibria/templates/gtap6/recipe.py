"""GTAP 6.2's recipe: base -> check -> the shock walked in K step periods."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import pyomo.environ as pyo

from equilibria.core.recipe import KindPlan, Period, Recipe, Solver
from equilibria.core.steps import freeze_other_periods, seed_from_prior
from equilibria.solver.capped import capped_solve
from equilibria.templates.gtap6.steps import apply_shock_path, divisia_carry, solved

# only a row whose two sides are exactly 0 at the start point (a log row at
# 0, a row of dead cells) keeps scale 1. Any positive threshold is a guess at
# the smallest live flow, and the data beat it: gtap6_20x41 has VXMD down to
# 3e-27 after calibration.SCALE (574 live cells below the former 1e-14, solved
# only to an absolute 1e-10: qxs(Rice, PER, COL) 8 points off in numeraire).
ZERO_ROW = 0.0
# a log below this is a ratio of 1 up to rounding (about 50 ulp): size 0. Logs
# carry no data unit, so this threshold does not depend on the data's scale
# (the Fisher rows at ``check`` are ``log(sum w x/x0)`` = 2e-16, and scaling
# that noise by its own size never converges).
LOG_ZERO = 1e-14


def size(expr: Any) -> float:
    """The size of an expression: sums and differences as the sum of their
    terms' sizes, products and quotients through their factors' sizes, any
    other node its absolute value, a log below ``LOG_ZERO`` 0. A small net of
    large terms (a tax revenue ``sum (PFOB - PM) QXS`` with no tax) is then
    not scaled beyond double precision."""
    from pyomo.core.expr.numeric_expr import (
        DivisionExpression,
        NegationExpression,
        ProductExpression,
        SumExpression,
        UnaryFunctionExpression,
    )

    if isinstance(expr, SumExpression):
        return sum(size(a) for a in expr.args)
    if isinstance(expr, NegationExpression):
        return size(expr.args[0])
    if isinstance(expr, ProductExpression):
        return size(expr.args[0]) * size(expr.args[1])
    if isinstance(expr, DivisionExpression):
        den = abs(float(pyo.value(expr.args[1])))
        return size(expr.args[0]) / den if den else abs(float(pyo.value(expr)))
    v = abs(float(pyo.value(expr)))
    if isinstance(expr, UnaryFunctionExpression) and expr.getname() == "log":
        return v if v >= LOG_ZERO else 0.0
    return v


def scaled_rows(jac: Any, scale: Any) -> Any:
    """``diag(1/scale) jac`` in CSC with every stored entry kept, the ones
    that are 0 at this point included: scipy's sparse product drops them, the
    pattern then changes between Newton steps, and MUMPS (which factors on
    the first pattern) fails and leaves a gradient step."""
    import scipy.sparse as sp

    coo = jac.tocoo()
    return sp.csc_matrix(
        (coo.data / scale[coo.row], (coo.row, coo.col)), shape=coo.shape
    )


def ipopt_relative(tol: float = 1e-10) -> Callable[[Any], str]:
    """IPOPT on the square system the steps left free, every active row
    scaled by ``1/max(size(lhs), size(rhs))`` at the start point
    (``user-scaling``, ``size`` the sum of absolute additive terms),
    so ``tol`` is relative per row: GTAP's flows span 12 orders of magnitude,
    and an absolute tolerance leaves the smallest ones unsolved (design
    log, 10x7 numeraire). Returns ``"optimal"`` or IPOPT's condition."""

    def solve(period_model: Any) -> str:
        model = period_model.pyomo
        if not list(model.component_data_objects(pyo.Objective, active=True)):
            model.add_component("_obj", pyo.Objective(expr=0.0))
        if model.component("scaling_factor") is None:
            model.scaling_factor = pyo.Suffix(direction=pyo.Suffix.EXPORT)
        sf = model.scaling_factor
        for c in model.component_data_objects(pyo.Constraint, active=True):
            lhs, rhs = c.expr.args
            n = max(size(lhs), size(rhs))
            sf[c] = 1.0 / n if n > ZERO_ROW else 1.0
        opt = pyo.SolverFactory("ipopt")
        opt.options["tol"] = tol
        opt.options["constr_viol_tol"] = tol
        opt.options["nlp_scaling_method"] = "user-scaling"
        res = capped_solve(opt, model, what="IPOPT (gtap6)", load_solutions=False)
        status = str(res.solver.termination_condition)
        if status in ("optimal", "locallyOptimal"):
            model.solutions.load_from(res)
            return "optimal"
        return status

    return solve


def _linsolve() -> str:
    """MUMPS when PyMUMPS imports (PyNumero's wrapper needs it), else scipy's
    complete LU (exact, but its fill does not fit 20x41)."""
    try:
        import mumps  # noqa: F401  # ty: ignore[import-not-found]
    except ImportError:
        return "direct"
    return "mumps"


def newton_relative(
    reltol: float = 1e-10,
    maxit: int = 50,
    linsolve: str | None = None,
    keep_nlps: bool = False,
) -> Callable[[Any], str]:
    """The repo's sparse Newton (``newton_tr``: dogleg trust region, exact
    Jacobian every step) on the square system the steps left free, built once
    per period as PyNumero's F and J of the Pyomo model (fixed cells are not
    columns, inactive rows not rows). It converges on the same relative
    measure as ``ipopt_relative``: every row divided by
    ``max(size(lhs), size(rhs))`` at the start point, and the Newton runs on
    the scaled rows (the step is the same; the trust region's merit
    ``||F/scale||^2`` then weighs a tiny flow's row like a large one), to
    ``||F/scale||_inf < reltol``. The linear solve is MUMPS when it imports (``linsolve``
    overrides). A period's NLP is freed only once the next period's NLP is
    built (``solve.nlps`` holds the live one): the MANAGE port crashed (rc
    138) when an NLP was freed before the next build of the same model.
    ``keep_nlps=True`` keeps them all (the old behaviour, for tests). Each call
    appends ``{"nit"`` (Newton steps taken), ``"nfact", "rel", "seconds", "linsolve", "n", "factor_failures"}`` to
    ``solve.stats``. Returns ``"optimal"`` or ``"newton: ..."``."""
    import time

    import numpy as np

    from equilibria.solver.newton_tr import newton_tr

    nlps: list[Any] = []
    stats: list[dict[str, Any]] = []
    method = linsolve or _linsolve()

    def solve(period_model: Any) -> str:
        from pyomo.contrib.pynumero.interfaces.pyomo_nlp import PyomoNLP

        t0 = time.perf_counter()
        model = period_model.pyomo
        if not list(model.component_data_objects(pyo.Objective, active=True)):
            model.add_component("_obj", pyo.Objective(expr=0.0))
        nlp = PyomoNLP(model)
        nlps.append(nlp)
        if not keep_nlps:
            del nlps[:-1]  # the previous period's NLP, now that this one exists
        n, m = nlp.n_primals(), nlp.n_eq_constraints()
        if nlp.n_ineq_constraints() or n != m:
            return f"newton: not square ({m} rows, {n} columns, " \
                f"{nlp.n_ineq_constraints()} inequalities)"  # fmt: skip
        rows = nlp.get_pyomo_equality_constraints()
        scale = np.empty(m)
        for i, c in enumerate(rows):
            lhs, rhs = c.expr.args
            s = max(size(lhs), size(rhs))
            scale[i] = s if s > ZERO_ROW else 1.0
        x0 = nlp.get_primals().copy()

        def F(x: np.ndarray) -> np.ndarray:
            nlp.set_primals(x)
            return nlp.evaluate_eq_constraints() / scale

        def J(x: np.ndarray) -> Any:
            nlp.set_primals(x)
            return scaled_rows(nlp.evaluate_jacobian_eq(), scale)

        res = newton_tr(
            F, J, x0, nlp.primals_lb(), nlp.primals_ub(),
            ftol=reltol, linsolve=method, maxit=maxit,
            row_names=[c.name for c in rows],
            col_names=[v.name for v in nlp.get_pyomo_variables()],
        )  # fmt: skip
        nlp.set_primals(res.x)
        nlp.load_state_into_pyomo()
        rel = float(np.abs(F(res.x)).max()) if m else 0.0
        stats.append({"nit": len(res.trace) - 1, "nfact": res.nfact, "rel": rel,
                      "seconds": time.perf_counter() - t0,
                      "linsolve": res.linsolve, "n": n,
                      "factor_failures": res.factor_failures})  # fmt: skip
        if res.success:
            return "optimal"
        return f"newton: no convergence in {res.nit} steps (relative {rel:.2e})"

    solve.nlps = nlps  # ty: ignore[missing-attribute]  # function attribute read by the caller
    solve.stats = stats  # ty: ignore[missing-attribute]  # function attribute read by the caller
    return solve


def newton_by_backend() -> Callable[[Any], str]:
    """The recipes' default solver: ``newton_family_relative`` for a family
    period model, ``newton_relative`` for a Pyomo one, each built on first
    use. A family model's ``backend`` is its recording, not the string
    ``"family"``, so the class decides."""
    from equilibria.family.periods import FamilyPeriodModel

    solvers: dict[bool, Callable[[Any], str]] = {}

    def solve(period_model: Any) -> str:
        family = isinstance(period_model, FamilyPeriodModel)
        if family not in solvers:
            solvers[family] = newton_family_relative() if family else newton_relative()
        return solvers[family](period_model)

    return solve


def _leaf_values(model: Any, period: str) -> dict[str, np.ndarray]:
    """Every variable's and mutable parameter's cells in ``period``, flat in
    the recorder's index order."""
    out: dict[str, np.ndarray] = {}
    for name in model.backend.var_domains:
        v = model.mp.vars[name]
        out[name] = v.value[v.period == period]
    for p in model.backend.param_domains:
        out[p] = np.asarray(model.state.find_component(p).data, dtype=float).ravel()
    return out


def record_size(res: Any, leaves: dict[str, np.ndarray]) -> float:
    """``max(size(lhs), size(rhs))`` of a recorded row (``family.recorder``
    tree) at the levels ``leaves``: ``size`` on the family's records, the
    same measure ``newton_relative`` takes of a Pyomo row."""
    from equilibria.family.recorder import _FUNCS, Node

    def val(x: Any) -> float:
        if not isinstance(x, Node):
            return float(x)
        op, a = x.op, x.args
        if op == "v":
            return float(leaves[a[0]][a[1]])
        if op == "add":
            return float(sum(val(c) for c in a[: x._n]))
        if op == "mul":
            return val(a[0]) * val(a[1])
        if op == "div":
            return val(a[0]) / val(a[1])
        if op == "pow":
            return val(a[0]) ** val(a[1])
        if op == "neg":
            return -val(a[0])
        return _FUNCS[op](val(a[0]))

    def sz(x: Any) -> float:
        if not isinstance(x, Node):
            return abs(float(x))
        op, a = x.op, x.args
        if op == "add":
            return sum(sz(c) for c in a[: x._n])
        if op == "neg":
            return sz(a[0])
        if op == "mul":
            return sz(a[0]) * sz(a[1])
        if op == "div":
            den = abs(val(a[1]))
            return sz(a[0]) / den if den else abs(val(x))
        v = abs(val(x))
        if op == "log":
            return v if v >= LOG_ZERO else 0.0
        return v

    return max(sz(res.lhs), sz(res.rhs))


def newton_family_relative(
    reltol: float = 1e-10,
    maxit: int = 50,
    linsolve: str | None = None,
    sizes: Literal["start", "first"] = "start",
) -> Callable[[Any], str]:
    """``newton_relative`` on the family backend: ``newton_tr`` on the active
    period's rows of a ``GenericFamilyPeriodModel`` (``newton_family``'s
    system: free cells are the columns, active rows the equations), every row
    divided by its size at the start point (``record_size``, rows of size
    ``ZERO_ROW`` by 1), to ``||F/scale||_inf < reltol``. MUMPS when it imports
    (``linsolve`` overrides), else scipy's direct LU. Each call appends
    ``{"period", "nit", "nfact", "rel", "abs", "seconds", "linsolve", "n",
    "analysed"}`` to ``solve.stats`` (``analysed``: MUMPS analysed the pattern in
    this call; it keeps that analysis for the later periods of the solver).
    ``sizes="first"`` keeps the row sizes of the first call for every later
    call: a start extrapolated along a path moves a row whose terms are 0 at
    the seed (a Divisia row's logs) to sizes near 1e-9, which would turn
    rounding noise into a relative residual over ``reltol`` (change
    gtapcour-hermite-path). Returns ``"optimal"`` or ``"newton: ..."``."""
    import time

    stats: list[dict[str, Any]] = []
    method = linsolve or _linsolve()
    # MUMPS's analysis of the first period, reused by every later period of the
    # same pattern (``newton_tr(mumps_keep=)``, as the GTAP 7 family route)
    keep: dict[str, Any] = {}
    if sizes not in ("start", "first"):
        raise ValueError(f"sizes={sizes!r}: expected 'start' or 'first'")
    kept: list[np.ndarray] = []

    def solve(model: Any) -> str:
        from equilibria.solver.newton_family import _active_period
        from equilibria.solver.newton_tr import newton_tr

        t0 = time.perf_counter()
        period = _active_period(model)
        ps = model.period_system(period)
        rows = np.flatnonzero(ps.active)
        n = ps.layout.n_cols
        if rows.size != n:
            return f"newton: not square ({rows.size} rows, {n} columns)"
        lb, ub = np.full(n, -np.inf), np.full(n, np.inf)
        for name, (slots, at) in ps.cols.items():
            lb[slots] = model.mp.vars[name].lb[at]
            ub[slots] = model.mp.vars[name].ub[at]
        if sizes == "start" or not kept:
            leaves = _leaf_values(model, period)
            kept[:] = [np.array([record_size(res, leaves)
                                 for recs in model.backend.records.values()
                                 for _, res in recs])]  # fmt: skip
        scale = kept[0][rows].copy()
        scale[~(scale > ZERO_ROW)] = 1.0

        def F(x: np.ndarray) -> np.ndarray:
            return ps.system.F(x)[rows] / scale

        def J(x: np.ndarray) -> Any:
            return scaled_rows(ps.system.jac(x).tocsr()[rows], scale)

        analysed: list[bool] = []
        res = newton_tr(F, J, ps.x0(), lb, ub, ftol=reltol, linsolve=method,
                        maxit=maxit, mumps_keep=keep,
                        on_symbolic_factorization=lambda: analysed.append(True))  # fmt: skip
        model.write_back(ps, res.x)
        f = F(res.x)
        rel = float(np.abs(f).max()) if rows.size else 0.0
        absr = float(np.abs(f * scale).max()) if rows.size else 0.0
        stats.append({"period": period, "nit": len(res.trace) - 1,
                      "nfact": res.nfact, "rel": rel, "abs": absr,
                      "seconds": time.perf_counter() - t0,
                      "linsolve": res.linsolve, "n": n,
                      "analysed": bool(analysed)})  # fmt: skip
        ok = res.success and rel < reltol
        model.last_solve = {"code": "optimal" if ok else "failed",
                            "residual": absr, "iterations": res.nit}  # fmt: skip
        if ok:
            return "optimal"
        return f"newton: no convergence in {res.nit} steps (relative {rel:.2e})"

    solve.stats = stats  # ty: ignore[missing-attribute]  # function attribute read by the caller
    return solve


def gtap6_path(steps: int = 4, solver: Solver | None = None) -> Recipe:
    """``base`` is the calibrated point, not solved; ``check`` solves with no
    shock (it absorbs the HAR's float32 noise and is the comparison base);
    ``step_1 ... step_K`` each solve the shock at ``k/K`` of its log size
    from the previous period, the Divisia rows chained (design Decision 1).
    Every solved period must converge. The default solver is
    ``newton_by_backend``: ``newton_relative`` on Pyomo (IPOPT ran 41 min on
    one 20x41 step without finishing), ``newton_family_relative`` on the
    family backend; ``ipopt_relative`` stays for comparison."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    solve = solver or newton_by_backend()
    return Recipe(
        periods=(
            Period("base", "calibrate"),
            Period("check", "replicate"),
            *(Period(f"step_{k}", "shock") for k in range(1, steps + 1)),
        ),
        plans={
            "calibrate": KindPlan(before=(freeze_other_periods,)),
            "replicate": KindPlan(
                before=(freeze_other_periods, seed_from_prior, divisia_carry),
                after=(solved,),
                solver=solve,
            ),
            "shock": KindPlan(
                before=(
                    freeze_other_periods,
                    seed_from_prior,
                    divisia_carry,
                    apply_shock_path,
                ),  # fmt: skip
                after=(solved,),
                solver=solve,
            ),
        },
    )
