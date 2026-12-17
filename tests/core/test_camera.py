"""The driver's camera: named points per period and at the end, only while a run
holds it (MAR-218)."""

from __future__ import annotations

from typing import Any

import pytest
from tests.core.test_driver import PERIODS, logging_plan, model

from equilibria.core import Exercise, camera
from equilibria.core.driver import fly
from equilibria.core.recipe import KindPlan, Recipe, StepContext
from equilibria.templates.simple_open import SimpleOpenEconomy

TARIFF_ABOLITION = {"tau_m": 0.0}
KINDS = ("calibrate", "replicate", "shock")


class Recorder:
    def __init__(self) -> None:
        self.points: list[tuple[str, str | None]] = []

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        self.points.append((point, period))


def _per_period(names: list[str]) -> list[tuple[str, str | None]]:
    return [(pt, p) for p in names for pt in ("start", "prepared", "solved")]


def test_points_in_order_on_simple_open() -> None:
    rec = Recorder()
    Exercise(SimpleOpenEconomy(), shock=TARIFF_ABOLITION, camera=rec).run()
    assert rec.points == [*_per_period(["base", "check", "shock"]), ("final", None)]


def test_no_camera_outside_a_run() -> None:
    rec = Recorder()
    seen: list[Any] = []

    def look(ctx: StepContext) -> None:
        seen.append(camera.current())

    plan = KindPlan(before=(look,))
    fly(model(), Recipe(PERIODS, dict.fromkeys(KINDS, plan)), camera=rec)
    assert seen == [rec, rec, rec]
    assert camera.current() is None


def test_camera_reset_after_exception() -> None:
    def boom(ctx: StepContext) -> None:
        raise RuntimeError("boom")

    plan = KindPlan(before=(boom,))
    with pytest.raises(RuntimeError, match="boom"):
        fly(model(), Recipe(PERIODS, dict.fromkeys(KINDS, plan)), camera=Recorder())
    assert camera.current() is None
    assert camera.depth() == 0


def test_nested_fly_keeps_camera_and_skips_final() -> None:
    rec = Recorder()
    inner = Recipe(PERIODS[:1], dict.fromkeys(KINDS, KindPlan()))

    def nested(ctx: StepContext) -> None:
        if ctx.period.name == "base":
            fly(model(), inner)

    outer = Recipe(PERIODS, dict.fromkeys(KINDS, KindPlan(before=(nested,))))
    fly(model(), outer, camera=rec)
    assert rec.points == [
        ("start", "base"),
        *_per_period(["base"]),
        ("prepared", "base"),
        ("solved", "base"),
        *_per_period(["check", "shock"]),
        ("final", None),
    ]


def test_run_without_camera_is_unchanged() -> None:
    plain = Exercise(SimpleOpenEconomy(), shock=TARIFF_ABOLITION).run()
    shot = Exercise(
        SimpleOpenEconomy(), shock=TARIFF_ABOLITION, camera=Recorder()
    ).run()
    assert {p: c["code"] for p, c in plain.items()} == {
        p: c["code"] for p, c in shot.items()
    }


def test_the_solver_is_called_between_prepared_and_solved() -> None:
    log: list[str] = []
    plan = logging_plan(log, "optimal")

    class Both(Recorder):
        def shoot(self, point, model, period, **extra):
            log.append(point)

    fly(model(), Recipe(PERIODS[:1], dict.fromkeys(KINDS, plan)), camera=Both())
    assert log == [
        "start", "base:before", "prepared", "solve", "solved", "base:after", "final",
    ]  # fmt: skip
