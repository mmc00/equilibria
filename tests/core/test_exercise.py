"""Exercise: one template, one recipe, one shock, its own @overwrite blocks."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Sequence
from typing import Any

import pytest
from tests.backends.test_pyomo_periods import single_period

from equilibria.backends.pyomo_periods import PyomoPeriodModel, reflect
from equilibria.core import Exercise
from equilibria.core.recipe import KindPlan, Period, Recipe

STATIC = Recipe(
    (
        Period("base", "calibrate"),
        Period("check", "replicate"),
        Period("shock", "shock"),
    ),
    {"calibrate": KindPlan(), "replicate": KindPlan(), "shock": KindPlan()},
)
NO_SHOCK = Recipe(
    (Period("base", "calibrate"), Period("check", "replicate")),
    {"calibrate": KindPlan(), "replicate": KindPlan()},
)


class FakeTemplate:
    def __init__(self) -> None:
        self.builds: list[tuple[tuple[str, ...], tuple[Any, ...]]] = []

    def build(self, periods: Sequence[str], overwrite: Sequence[Any] = ()) -> Any:
        self.builds.append((tuple(periods), tuple(overwrite)))
        return PyomoPeriodModel(reflect(single_period(), periods))

    def default_recipe(self) -> Recipe:
        return STATIC


def test_run_builds_and_flies_the_default_recipe() -> None:
    template = FakeTemplate()
    ex = Exercise(template)
    assert ex.model is None
    results = ex.run()
    assert set(results) == {"base", "check", "shock"}
    assert template.builds == [(("base", "check", "shock"), ())]
    assert ex.model is not None


def test_a_shock_without_a_shock_period_fails_at_creation() -> None:
    with pytest.raises(ValueError, match="shock"):
        Exercise(FakeTemplate(), recipe=NO_SHOCK, shock={"tau": 0.0})


def test_an_empty_shock_needs_no_shock_period() -> None:
    assert set(Exercise(FakeTemplate(), recipe=NO_SHOCK).run()) == {"base", "check"}


def test_each_run_gets_its_own_model() -> None:
    ex = Exercise(FakeTemplate())
    ex.run()
    first = ex.model
    ex.run()
    assert ex.model is not first


class ScopedTemplate(FakeTemplate):
    """A template with a run scope: records when it is entered and left."""

    def __init__(self) -> None:
        super().__init__()
        self.log: list[str] = []

    @contextlib.contextmanager
    def run_scope(self) -> Generator[None]:
        self.log.append(f"enter after {len(self.builds)} build")
        try:
            yield
        finally:
            self.log.append("exit")

    def default_recipe(self) -> Recipe:
        def step(ctx: Any) -> None:
            self.log.append(ctx.period.name)

        plan = KindPlan(before=(step,))
        return Recipe(
            STATIC.periods, dict.fromkeys(("calibrate", "replicate", "shock"), plan)
        )


def test_run_flies_every_period_inside_the_template_run_scope() -> None:
    template = ScopedTemplate()
    Exercise(template).run()
    assert template.log == ["enter after 1 build", "base", "check", "shock", "exit"]


def test_the_run_scope_is_left_when_a_step_raises() -> None:
    template = ScopedTemplate()

    def boom(ctx: Any) -> None:
        raise RuntimeError("bug")

    recipe = Recipe(
        STATIC.periods,
        {k: KindPlan(before=(boom,)) for k in ("calibrate", "replicate", "shock")},
    )
    with pytest.raises(RuntimeError, match="bug"):
        Exercise(template, recipe=recipe).run()
    assert template.log == ["enter after 1 build", "exit"]


def test_overwrite_reaches_the_template_build() -> None:
    template = FakeTemplate()
    Exercise(template, overwrite=["my_block"]).run()
    assert template.builds == [(("base", "check", "shock"), ("my_block",))]


def _recipe(shock_code: str) -> Recipe:
    """The static recipe with a check that solves and a shock that ends in ``shock_code``."""
    return Recipe(
        STATIC.periods,
        {
            "calibrate": KindPlan(),
            "replicate": KindPlan(solver=lambda m: "optimal"),
            "shock": KindPlan(solver=lambda m: shock_code),
        },
    )


def test_require_solved_passes_when_every_solved_period_is_optimal() -> None:
    ex = Exercise(FakeTemplate(), recipe=_recipe("optimal"))
    ex.run()
    ex.require_solved()  # base has no solver ("not solved"): it does not count


@pytest.mark.parametrize(
    "code", ["code 2", "error: RuntimeError: Unable to import path_capi_python"]
)
def test_require_solved_names_each_period_that_did_not_solve(code: str) -> None:
    # PATH missing on the Pyomo route: the shock's code is an error, its levels are
    # the starting point, and results() used to turn them into 0 % changes.
    ex = Exercise(FakeTemplate(), recipe=_recipe(code))
    ex.run()
    with pytest.raises(RuntimeError, match="shock") as err:
        ex.require_solved()
    assert code in str(err.value)
    assert "check (" not in str(err.value)


def test_require_solved_before_a_run_says_to_run_it() -> None:
    with pytest.raises(RuntimeError, match=r"ex\.run\(\)"):
        Exercise(FakeTemplate()).require_solved()
