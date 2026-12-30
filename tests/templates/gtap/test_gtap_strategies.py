"""Shock strategies over PeriodModel: in steps (GEMPACK Gragg path) and Johansen."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, cast

import pyomo.environ as pyo
import pytest

from equilibria.backends.pyomo_periods import PyomoPeriodModel, reflect
from equilibria.core import camera
from equilibria.templates.gtap.strategies import (
    in_steps,
    johansen,
    once_then_in_steps,
    shocked_cells,
)

PERIODS = ("base", "check", "shock")


def _model(chk: float = 2.0, full: float = 2.5) -> PyomoPeriodModel:
    """``x`` an instrument (fixed), ``y[a]`` free, ``w`` free and indexed by the
    period alone; the shock moves ``x`` from ``chk`` to ``full``."""
    sp: Any = pyo.ConcreteModel()
    x = cast("Any", pyo.Var(initialize=chk))
    sp.x = x
    x.fix()
    sp.y = pyo.Var(["a"], initialize=2 * chk)
    sp.w = pyo.Var(initialize=chk)
    sp.e = pyo.Constraint(rule=lambda mm: mm.y["a"] == 2 * mm.x)
    m = PyomoPeriodModel(reflect(sp, PERIODS))
    m.fix("x", (), "shock", full)
    return m


def _solver(f: Callable[[float], float], log: list[float], fail_at: int = 0):
    """Sets ``y = f(x)`` in the shock period; fails on call ``fail_at`` (1-based)."""

    def solve(m: Any) -> str:
        x = m.value("x", (), "shock")
        log.append(x)
        if fail_at and len(log) == fail_at:
            return "code 2"
        m.set_value("y", ("a",), "shock", f(x))
        m.set_value("w", (), "shock", x)
        return "optimal"

    return solve


def test_shocked_cells() -> None:
    assert shocked_cells(_model()) == [("x", (), 2.0, 2.5)]
    assert shocked_cells(_model(full=2.0)) == []


def test_in_steps_path_is_a_straight_line() -> None:
    """GEMPACK's path: the welfare decomposition adds up along it."""
    log: list[float] = []
    m = _model()
    assert in_steps((0.5,))(m, _solver(lambda x: 2 * x, log)) == "optimal"
    assert log == pytest.approx([2.25, 2.5])


def test_in_steps_shoots_each_solved_step() -> None:
    seen: list[tuple[float, float]] = []

    class Recorder:
        def shoot(self, point: str, model: Any, period: Any, **extra: Any) -> None:
            assert (point, period) == ("shock step", "shock")
            seen.append((extra["share"], model.value("x", (), "shock")))

    with camera.active(Recorder()):
        in_steps((0.5,))(_model(), _solver(lambda x: 2 * x, []))
    assert seen == [(0.5, pytest.approx(2.25)), (1.0, 2.5)]


def test_in_steps_stops_at_first_failure() -> None:
    log: list[float] = []
    m = _model()
    status = in_steps((0.25, 0.5, 1.0))(m, _solver(lambda x: 2 * x, log, fail_at=2))
    assert status == "code 2"
    assert len(log) == 2
    assert m.value("x", (), "shock") == 2.5 and m.is_fixed("x", (), "shock")


def test_in_steps_through_zero() -> None:
    log: list[float] = []
    m = _model(chk=-1.0, full=1.0)
    in_steps((0.5,))(m, _solver(lambda x: 2 * x, log))
    assert log == pytest.approx([0.0, 1.0])


def _family(m: PyomoPeriodModel) -> Any:
    cast("Any", m).backend = "family"
    return m


def test_a_shock_that_solves_is_solved_once() -> None:
    log: list[float] = []
    status = once_then_in_steps(_family(_model()), _solver(lambda x: 2 * x, log))
    assert status == "optimal" and log == [2.5]


def test_a_shock_that_fails_is_tried_in_two_steps_from_its_start() -> None:
    """The point where the first solve stopped is not the start of the second."""
    xs: list[float] = []
    starts: list[float] = []

    def solve(m: Any) -> str:
        xs.append(m.value("x", (), "shock"))
        starts.append(m.value("y", ("a",), "shock"))
        m.set_value("y", ("a",), "shock", 99.0 if len(xs) == 1 else 2 * xs[-1])
        return "code 2" if len(xs) == 1 else "optimal"

    m = _family(_model())
    with pytest.warns(UserWarning, match="trying again in steps"):
        assert once_then_in_steps(m, solve) == "optimal"
    assert xs == pytest.approx([2.5, 2.0 * (2.5 / 2.0) ** 0.5, 2.5])
    assert starts == pytest.approx([4.0, 4.0, 2 * xs[1]])
    assert m.value("y", ("a",), "shock") == pytest.approx(5.0)


def test_a_step_that_fails_is_halved_from_the_last_point_solved() -> None:
    """MAR-370: the solver reaches a third of the shock from where it is, not more."""
    done: list[float] = []
    tried: list[tuple[float, bool]] = []

    def solve(m: Any) -> str:
        x = m.value("x", (), "shock")
        lam = math.log(x / 2.0) / math.log(2.5 / 2.0)
        start = m.value("y", ("a",), "shock")
        ok = lam - (done[-1] if done else 0.0) < 0.34
        tried.append((round(lam, 6), ok))
        assert start == pytest.approx(4.0 * 1.25 ** (done[-1] if done else 0.0))
        m.set_value("y", ("a",), "shock", 2 * x if ok else 99.0)
        if ok:
            done.append(lam)
        return "optimal" if ok else "code 2"

    m = _family(_model())
    with pytest.warns(UserWarning, match="trying again in steps"):
        assert once_then_in_steps(m, solve) == "optimal"
    assert [lam for lam, ok in tried if ok] == [0.25, 0.5, 0.75, 1.0]
    assert [lam for lam, ok in tried if not ok] == [1.0, 0.5]
    assert m.value("x", (), "shock") == 2.5


def test_a_shock_with_no_solution_stops_at_the_shortest_step() -> None:
    log: list[float] = []

    def solve(m: Any) -> str:
        log.append(m.value("x", (), "shock"))
        return "code 2"

    with pytest.warns(UserWarning, match="trying again in steps"):
        assert once_then_in_steps(_family(_model()), solve) == "code 2"
    lam = [1.0, 0.5, 0.25, 0.125, 0.0625]
    assert log == pytest.approx([2.0 * 1.25**x for x in lam])


def test_a_model_that_says_why_is_told_how_far_the_steps_got() -> None:
    """The solver reaches 40 % of the shock and no more."""

    def solve(m: Any) -> str:
        lam = math.log(m.value("x", (), "shock") / 2.0) / math.log(2.5 / 2.0)
        return "optimal" if lam < 0.4 else "code 2"

    m = _family(_model())
    m.solved_share = None
    with pytest.warns(UserWarning, match="trying again in steps"):
        assert once_then_in_steps(m, solve) == "code 2"
    assert m.solved_share == 0.375
    assert in_steps((0.2, 0.3))(m, solve) == "code 2"
    assert m.solved_share == 0.3


def test_a_second_try_that_fails_too_says_so() -> None:
    m = _family(_model())
    with pytest.warns(UserWarning, match="trying again in steps"):
        assert once_then_in_steps(m, lambda m: "code 2") == "code 2"
    assert m.value("x", (), "shock") == 2.5 and m.is_fixed("x", (), "shock")


def test_pyomo_solves_the_shock_once() -> None:
    log: list[float] = []
    status = once_then_in_steps(_model(), _solver(lambda x: 2 * x, log, fail_at=1))
    assert status == "code 2" and log == [2.5]


def test_johansen_linear_model_is_exact() -> None:
    m = _model(chk=-1.0, full=1.0)
    m.set_value("y", ("a",), "check", -2.0)
    assert johansen()(m, _solver(lambda x: 2 * x, [])) == "optimal"
    assert m.value("y", ("a",), "shock") == pytest.approx(2.0, abs=1e-9)
    assert m.value("x", (), "shock") == 1.0


def test_johansen_positive_uses_log_slope() -> None:
    m = _model(chk=2.0, full=2.2)
    m.set_value("y", ("a",), "check", 4.0)
    johansen()(m, _solver(lambda x: x**2, []))
    pct = 0.1
    assert m.value("y", ("a",), "shock") == pytest.approx(4.0 * (1 + 2 * pct), rel=1e-9)


def test_johansen_steps_period_only_cells() -> None:
    """A cell indexed by the period alone gets its linear step too, not the
    level of the last solve (λ = -2h)."""
    m = _model(chk=2.0, full=2.5)
    johansen()(m, _solver(lambda x: 2 * x, []))
    assert m.value("w", (), "shock") == pytest.approx(2.5)


def test_johansen_runs_after_at_each_point() -> None:
    seen: list[float] = []
    m = _model()
    m.set_value("y", ("a",), "check", 4.0)
    johansen(after=lambda mm: seen.append(mm.value("x", (), "shock")))(
        m, _solver(lambda x: 2 * x, [])
    )
    assert len(seen) == 4


def test_johansen_failure_returns_status_and_restores_shock() -> None:
    m = _model()
    m.set_value("y", ("a",), "check", 4.0)
    status = johansen()(m, _solver(lambda x: 2 * x, [], fail_at=1))
    assert status == "code 2"
    assert m.value("x", (), "shock") == 2.5


@pytest.mark.parametrize("strategy", [in_steps((0.5,)), johansen()])
def test_no_shock_raises(strategy: Any) -> None:
    with pytest.raises(ValueError, match="no shocked cell"):
        strategy(_model(full=2.0), _solver(lambda x: 2 * x, []))
