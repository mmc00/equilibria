"""fly: the driver runs each period's steps, solves and measures, knowing no model."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.backends.test_pyomo_periods import single_period

from equilibria.backends.pyomo_periods import PyomoPeriodModel, reflect
from equilibria.core import driver
from equilibria.core.driver import fly
from equilibria.core.recipe import KindPlan, Period, Recipe, StepContext

PERIODS = (
    Period("base", "calibrate"),
    Period("check", "replicate"),
    Period("shock", "shock"),
)


def logging_plan(log: list[str], code: str | None) -> KindPlan:
    def before(ctx: StepContext) -> None:
        log.append(f"{ctx.period.name}:before")

    def after(ctx: StepContext) -> None:
        log.append(f"{ctx.period.name}:after")

    def solver(model: Any) -> str:
        log.append("solve")
        assert code is not None
        return code

    return KindPlan(before=(before,), after=(after,), solver=solver if code else None)


def model() -> Any:
    return PyomoPeriodModel(reflect(single_period(), [p.name for p in PERIODS]))


def test_runs_before_solve_after_in_order_for_each_period() -> None:
    log: list[str] = []
    plan = logging_plan(log, "optimal")
    recipe = Recipe(PERIODS, dict.fromkeys(("calibrate", "replicate", "shock"), plan))
    fly(model(), recipe)
    assert log == [
        "base:before", "solve", "base:after",
        "check:before", "solve", "check:after",
        "shock:before", "solve", "shock:after",
    ]  # fmt: skip


def test_a_period_without_solver_is_not_solved() -> None:
    log: list[str] = []
    solved = logging_plan(log, "optimal")
    recipe = Recipe(
        PERIODS,
        {"calibrate": logging_plan(log, None), "replicate": solved, "shock": solved},
    )
    results = fly(model(), recipe)
    assert results["base"]["code"] == "not solved"
    assert log[:3] == ["base:before", "base:after", "check:before"]


def test_a_failed_period_is_reported_and_the_next_still_runs() -> None:
    log: list[str] = []
    recipe = Recipe(
        PERIODS,
        {
            "calibrate": logging_plan(log, "optimal"),
            "replicate": logging_plan(log, "infeasible"),
            "shock": logging_plan(log, "optimal"),
        },
    )
    results = fly(model(), recipe)
    assert [results[p]["code"] for p in ("base", "check", "shock")] == [
        "optimal",
        "infeasible",
        "optimal",
    ]
    assert log[-1] == "shock:after"


def test_residual_is_measured_on_the_period_rows() -> None:
    m = model()
    m.set_value("x", ("a",), "shock", 7.0)
    plan = KindPlan()
    results = fly(
        m, Recipe(PERIODS, dict.fromkeys(("calibrate", "replicate", "shock"), plan))
    )
    assert results["check"]["residual"] == pytest.approx(0.0, abs=1e-12)
    assert results["shock"]["residual"] == pytest.approx(0.9)


def test_steps_see_the_template_shock_and_prior() -> None:
    seen: list[tuple] = []

    def look(ctx: StepContext) -> None:
        seen.append((ctx.template, dict(ctx.shock), ctx.prior and ctx.prior.name))

    plan = KindPlan(before=(look,))
    recipe = Recipe(PERIODS, dict.fromkeys(("calibrate", "replicate", "shock"), plan))
    fly(model(), recipe, template="T", shock={"tau": 0.0})
    assert seen == [
        ("T", {"tau": 0.0}, None),
        ("T", {"tau": 0.0}, "base"),
        ("T", {"tau": 0.0}, "check"),
    ]


def test_driver_stays_small() -> None:
    assert len(Path(driver.__file__).read_text().splitlines()) <= 300


def test_a_solver_that_raises_is_reported_and_the_next_period_still_runs() -> None:
    log: list[str] = []

    def explode(model: Any) -> str:
        raise ZeroDivisionError("division by zero in the writer")

    recipe = Recipe(
        PERIODS,
        {
            "calibrate": logging_plan(log, "optimal"),
            "replicate": KindPlan(solver=explode),
            "shock": logging_plan(log, "optimal"),
        },
    )
    results = fly(model(), recipe)
    assert results["check"]["code"].startswith("error: ZeroDivisionError")
    assert "division by zero" in results["check"]["code"]
    assert results["shock"]["code"] == "optimal"
    assert log[-1] == "shock:after"


def test_a_model_that_can_say_why_a_period_failed_is_asked() -> None:
    m = model()
    m.why_not_solved = lambda period: f"Stuck on gas in {period}."
    plan = logging_plan([], "code 2")
    good = logging_plan([], "optimal")
    recipe = Recipe(PERIODS, {"calibrate": good, "replicate": good, "shock": plan})
    with pytest.warns(UserWarning, match="period shock did not solve. Stuck on gas"):
        results = fly(m, recipe)
    assert results["shock"]["why"] == "Stuck on gas in shock."
    assert "why" not in results["check"]


def test_after_steps_see_the_status() -> None:
    seen: list[str | None] = []

    def note(ctx: StepContext) -> None:
        seen.append(ctx.status)

    plan = KindPlan(before=(note,), after=(note,), solver=lambda m: "code 2")
    recipe = Recipe((Period("base", "calibrate"),), {"calibrate": plan})
    fly(model(), recipe)
    assert seen == [None, "code 2"]


def test_fly_period_runs_one_period_as_fly_does() -> None:
    """Period by period, in the recipe's order, it gives what fly gives: the same
    steps in the same order, each seeing the same prior, template and shock."""
    from equilibria.core.driver import fly_period

    def run(by_period: bool) -> tuple[list, list, dict]:
        log: list[str] = []
        seen: list[tuple] = []
        plan = logging_plan(log, "optimal")

        def look(ctx: StepContext) -> None:
            seen.append((ctx.template, dict(ctx.shock), ctx.prior and ctx.prior.name))

        plan = KindPlan(
            before=(look, *plan.before), after=plan.after, solver=plan.solver
        )
        recipe = Recipe(
            PERIODS, dict.fromkeys(("calibrate", "replicate", "shock"), plan)
        )
        m = model()
        if by_period:
            results = {
                p.name: fly_period(m, recipe, p.name, template="T", shock={"tau": 1.0})
                for p in PERIODS
            }
        else:
            results = fly(m, recipe, template="T", shock={"tau": 1.0})
        return log, seen, results

    assert run(by_period=True) == run(by_period=False)


def test_fly_period_names_the_recipe_periods_when_unknown() -> None:
    from equilibria.core.driver import fly_period

    recipe = Recipe(
        PERIODS, dict.fromkeys(("calibrate", "replicate", "shock"), KindPlan())
    )
    with pytest.raises(ValueError, match="base, check, shock"):
        fly_period(model(), recipe, "nope")
