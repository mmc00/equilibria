"""The check of a solved point: a solver's "optimal" is not enough (MAR-371)."""

from __future__ import annotations

import math
from typing import Any

import pytest
from tests.core.test_driver import PERIODS, model

from equilibria.core.driver import fly
from equilibria.core.recipe import KindPlan, Recipe, StepContext
from equilibria.core.run_check import RunCheck

KINDS = ("calibrate", "replicate", "shock")


def _fly(status: str, check: Any) -> dict[str, dict[str, Any]]:
    plan = KindPlan(solver=lambda m: status, check=check)
    return fly(model(), Recipe(PERIODS, dict.fromkeys(KINDS, plan)))


def test_a_problem_found_by_the_check_replaces_optimal() -> None:
    def check(ctx: StepContext) -> str | None:
        return "walras off" if ctx.period.name == "shock" else None

    codes = _fly("optimal", check)
    assert [codes[p.name]["code"] for p in PERIODS] == [
        "optimal",
        "optimal",
        "walras off",
    ]


def test_a_solve_that_failed_keeps_its_own_code() -> None:
    codes = _fly("infeasible", lambda ctx: "walras off")
    assert codes["shock"]["code"] == "infeasible"


def test_the_steps_after_the_solve_see_the_failed_status() -> None:
    seen: list[str | None] = []
    plan = KindPlan(
        solver=lambda m: "optimal",
        check=lambda ctx: "walras off",
        after=(lambda ctx: seen.append(ctx.status),),
    )
    fly(model(), Recipe(PERIODS[:1], {"calibrate": plan}))
    assert seen == ["walras off"]


# The gaps are the recorded 40x10 runs of MAR-371 (world income ~20).
@pytest.mark.parametrize("gap", [0.2979183993640024, 0.008134481542515382, math.nan])
def test_a_wrong_point_is_a_problem(gap: float) -> None:
    c = RunCheck("shock", gap=gap, income=20.0, worst_row="eq_pvaeq[CAN,gas,shock]",
                 worst_residual=1.095)  # fmt: skip
    assert c.problem is not None
    assert "walras" in c.problem and "eq_pvaeq[CAN,gas,shock]" in c.problem


# 1.2e-10: 40x10 solved right; 5.6e-8: the largest of 3x3/10x7 on both backends;
# 5.3e-6: altertax on 3x3.
@pytest.mark.parametrize("gap", [1.2e-10, 5.6e-8, 5.3e-6])
def test_solver_noise_is_not_a_problem(gap: float) -> None:
    assert RunCheck("shock", gap=gap, income=20.0).problem is None


def test_a_gap_that_was_not_measured_is_not_a_problem() -> None:
    assert RunCheck("shock", gap=None, income=20.0).problem is None
