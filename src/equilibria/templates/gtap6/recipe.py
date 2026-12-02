"""GTAP 6.2's recipe: base -> check -> the shock walked in K step periods."""

from __future__ import annotations

from equilibria.core.recipe import KindPlan, Period, Recipe, Solver
from equilibria.core.steps import freeze_other_periods, seed_from_prior
from equilibria.solver.ipopt import ipopt
from equilibria.templates.gtap6.steps import apply_shock_path, divisia_carry, solved


def gtap6_path(steps: int = 4, solver: Solver | None = None) -> Recipe:
    """``base`` is the calibrated point, not solved; ``check`` solves with no
    shock (it absorbs the HAR's float32 noise and is the comparison base);
    ``step_1 ... step_K`` each solve the shock at ``k/K`` of its log size
    from the previous period, the Divisia rows chained (design Decision 1).
    Every solved period must converge."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    solve = solver or ipopt()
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
