"""GTAP 6.2's recipe: base -> check -> the shock walked in K step periods."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pyomo.environ as pyo

from equilibria.core.recipe import KindPlan, Period, Recipe, Solver
from equilibria.core.steps import freeze_other_periods, seed_from_prior
from equilibria.templates.gtap6.steps import apply_shock_path, divisia_carry, solved

# a row whose two sides are both below this is a row of nothing at the start
# point (a log row at 0, ``1 - sum == 0``): it keeps scale 1. The smallest
# live flow is 2e-12 (VXMD = 2e-6 in gtap6_10x7, times calibration.SCALE).
ZERO_ROW = 1e-14


def size(expr: Any) -> float:
    """The size of an expression: sums and differences as the sum of their
    terms' sizes, products and quotients through their factors' sizes, any
    other node its absolute value. A small net of large terms (a tax revenue
    ``sum (PFOB - PM) QXS`` with no tax) is then not scaled beyond double
    precision."""
    from pyomo.core.expr.numeric_expr import (
        DivisionExpression,
        NegationExpression,
        ProductExpression,
        SumExpression,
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
    return abs(float(pyo.value(expr)))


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
        res = opt.solve(model, load_solutions=False)
        status = str(res.solver.termination_condition)
        if status in ("optimal", "locallyOptimal"):
            model.solutions.load_from(res)
            return "optimal"
        return status

    return solve


def gtap6_path(steps: int = 4, solver: Solver | None = None) -> Recipe:
    """``base`` is the calibrated point, not solved; ``check`` solves with no
    shock (it absorbs the HAR's float32 noise and is the comparison base);
    ``step_1 ... step_K`` each solve the shock at ``k/K`` of its log size
    from the previous period, the Divisia rows chained (design Decision 1).
    Every solved period must converge."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    solve = solver or ipopt_relative()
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
