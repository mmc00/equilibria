"""SIMPLE's recipe: comparative statics, base -> check -> shock."""

from __future__ import annotations

from equilibria.core.recipe import KindPlan, Period, Recipe, Solver
from equilibria.core.steps import freeze_other_periods, seed_from_prior
from equilibria.solver.ipopt import ipopt
from equilibria.templates.horridge_simple.steps import apply_shock, divisia_xgdp


def simple_static(solver: Solver | None = None, xgdp_points: int = 32) -> Recipe:
    """``base`` is the calibrated point and is not solved (as in GEMSIM);
    ``check`` solves with no shock (a replication test against GEMSIM's check
    period); ``shock`` solves with the exercise's shocks (from the cmf).
    Each period starts from the previous one. After the shock's solve,
    ``divisia_xgdp`` solves ``xgdp_points - 1`` more points along the shock for
    xgdp (design Decision 1)."""
    solve = solver or ipopt()
    return Recipe(
        periods=(
            Period("base", "calibrate"),
            Period("check", "replicate"),
            Period("shock", "shock"),
        ),
        plans={
            "calibrate": KindPlan(before=(freeze_other_periods,)),
            "replicate": KindPlan(
                before=(freeze_other_periods, seed_from_prior), solver=solve
            ),
            "shock": KindPlan(
                before=(freeze_other_periods, seed_from_prior, apply_shock),
                after=(divisia_xgdp(xgdp_points),),
                solver=solve,
            ),
        },
    )
