"""The Pyomo time cap (ADR-0014): a Pyomo run stops past its cap; JAX never does.

Every test runs with a tiny cap (``EQUILIBRIA_PYOMO_MAX_MINUTES``) and a fake slow
solve, so the whole file takes a few seconds.
"""

from __future__ import annotations

import time
from typing import Any, cast

import numpy as np
import pytest
import scipy.sparse as sp

from equilibria.core import time_cap
from equilibria.core.exercise import Exercise
from equilibria.core.recipe import KindPlan, Period, Recipe
from equilibria.core.time_cap import (
    ALLOW_ENV,
    MAX_ENV,
    PYOMO_MAX_MINUTES,
    PyomoTimeCapExceeded,
)
from equilibria.solver import capped

TINY = 0.002  # minutes: 0.12 s
SLOW = 0.3  # seconds a fake solve sleeps, past TINY


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(ALLOW_ENV, raising=False)
    monkeypatch.delenv(MAX_ENV, raising=False)


# --- the cap and its environment ---------------------------------------------


def test_the_default_cap_is_three_minutes() -> None:
    assert PYOMO_MAX_MINUTES == 3.0
    assert time_cap.cap_minutes() == 3.0


def test_the_environment_may_lower_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, "1.5")
    assert time_cap.cap_minutes() == 1.5


def test_the_environment_cannot_raise_the_cap_without_the_allow_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MAX_ENV, "20")
    assert time_cap.cap_minutes() == PYOMO_MAX_MINUTES


def test_the_allow_key_lifts_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(ALLOW_ENV, "1")
    assert time_cap.cap_minutes() is None
    monkeypatch.setenv(MAX_ENV, "25")
    assert time_cap.cap_minutes() == 25.0


@pytest.mark.parametrize("raw", ["abc", "0", "-1"])
def test_a_bad_cap_is_an_error(monkeypatch: pytest.MonkeyPatch, raw: str) -> None:
    monkeypatch.setenv(MAX_ENV, raw)
    with pytest.raises(ValueError, match=MAX_ENV):
        time_cap.cap_minutes()


def test_the_message_says_to_run_it_on_jax() -> None:
    msg = time_cap.message("Exercise.run of x", 200.0, 180.0)
    assert "3 minutes" in msg
    assert 'backend="family"' in msg and "JAX" in msg and "port-to-jax" in msg
    assert f"{ALLOW_ENV}=1" in msg


# --- the clock -----------------------------------------------------------------


def test_check_is_a_no_op_without_a_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    time.sleep(SLOW)
    time_cap.check("anywhere")
    assert time_cap.remaining() is None


def test_check_raises_past_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    with time_cap.pyomo_run("a run"):
        time_cap.check("the start")
        time.sleep(SLOW)
        with pytest.raises(PyomoTimeCapExceeded, match="a run, at the end"):
            time_cap.check("the end")


def test_a_nested_run_keeps_the_outer_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    with time_cap.pyomo_run("outer"):
        time.sleep(SLOW)
        with time_cap.pyomo_run("inner"):
            with pytest.raises(PyomoTimeCapExceeded, match="outer"):
                time_cap.check("inside")


def test_no_clock_inside_exempt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    with time_cap.exempt(), time_cap.pyomo_run("a Pyomo solve inside JAX"):
        time.sleep(SLOW)
        time_cap.check("inside")
        assert time_cap.remaining() is None


def test_the_cap_is_not_an_exception_a_fallback_can_swallow() -> None:
    assert not issubclass(PyomoTimeCapExceeded, Exception)


# --- the exercise and the driver -----------------------------------------------


class _Model:
    def __init__(self, backend: str) -> None:
        self.backend = backend

    def residual(self, period: str) -> float:
        return 0.0


class _Template:
    name = "fake"

    def __init__(self, backend: str, build_seconds: float = 0.0) -> None:
        self.backend = backend
        self.build_seconds = build_seconds

    def build(self, periods: Any, overwrite: Any = ()) -> _Model:
        time.sleep(self.build_seconds)
        return _Model(getattr(self, "backend", "pyomo"))

    def default_recipe(self) -> Recipe:
        return _recipe(lambda m: "optimal")


def _recipe(solver: Any) -> Recipe:
    return Recipe(
        (Period("base", "calibrate"), Period("shock", "shock")),
        {
            "calibrate": KindPlan(solver=lambda m: "optimal"),
            "shock": KindPlan(solver=solver),
        },
    )


def _exercise(template: _Template, recipe: Recipe | None = None) -> Exercise:
    return Exercise(cast("Any", template), recipe)


def _slow_solver(model: Any) -> str:
    time.sleep(SLOW)
    return "optimal"


def test_a_slow_pyomo_run_stops(monkeypatch: pytest.MonkeyPatch) -> None:
    """The driver reports a failing solve as a status, but not the cap: the
    run stops."""
    monkeypatch.setenv(MAX_ENV, str(TINY))
    ex = _exercise(_Template("pyomo"), _recipe(_slow_solver))
    with pytest.raises(PyomoTimeCapExceeded, match="Exercise.run of fake"):
        ex.run()
    assert ex.codes is None


def test_the_build_counts(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    ex = _exercise(_Template("pyomo", build_seconds=SLOW))
    with pytest.raises(PyomoTimeCapExceeded, match="the end of the model build"):
        ex.run()


def test_a_template_without_a_backend_is_pyomo(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    t = _Template("pyomo")
    del t.backend
    with pytest.raises(PyomoTimeCapExceeded):
        _exercise(t, _recipe(_slow_solver)).run()


def test_the_family_backend_is_never_capped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    codes = _exercise(_Template("family"), _recipe(_slow_solver)).run()
    assert codes["shock"]["code"] == "optimal"


def test_a_fast_pyomo_run_passes(monkeypatch: pytest.MonkeyPatch) -> None:
    codes = _exercise(_Template("pyomo")).run()
    assert codes["shock"]["code"] == "optimal"


def test_the_allow_key_lets_a_slow_run_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    monkeypatch.setenv(ALLOW_ENV, "1")
    monkeypatch.delenv(MAX_ENV)
    codes = _exercise(_Template("pyomo"), _recipe(_slow_solver)).run()
    assert codes["shock"]["code"] == "optimal"


# --- the solvers ----------------------------------------------------------------


def test_newton_tr_stops_between_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    """One long solve stops at the cap: newton_tr checks the clock every step."""
    from equilibria.solver.newton_tr import newton_tr

    monkeypatch.setenv(MAX_ENV, str(TINY))
    n = 5
    A = sp.identity(n, format="csr")

    def F(x: np.ndarray) -> np.ndarray:
        time.sleep(0.05)
        return np.exp(x) - 2.0

    def J(x: np.ndarray) -> Any:
        return sp.diags(np.exp(x)) @ A

    x0 = np.full(n, 30.0)  # far: many steps
    big = np.full(n, 1e6)
    with time_cap.pyomo_run("newton_tr on Pyomo"):
        with pytest.raises(PyomoTimeCapExceeded, match="newton_tr step"):
            newton_tr(F, J, x0, -big, big, linsolve="direct", maxit=500, ftol=1e-14)


def test_newton_tr_is_not_capped_without_a_clock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from equilibria.solver.newton_tr import newton_tr

    monkeypatch.setenv(MAX_ENV, str(TINY))
    n = 3

    def F(x: np.ndarray) -> np.ndarray:
        time.sleep(0.05)
        return x - 1.0

    def J(x: np.ndarray) -> Any:
        return sp.identity(n, format="csr")

    big = np.full(n, 1e6)
    res = newton_tr(F, J, np.zeros(n), -big, big, linsolve="direct", maxit=50)
    assert res.success


class _FakeOpt:
    """A Pyomo-like solver that is not an executable (no ``timelimit``)."""

    def __init__(self, name: str, seconds: float, status: str = "optimal") -> None:
        self.name = name
        self.options: dict[str, Any] = {}
        self.seconds = seconds
        self.status = status
        self.kwargs: dict[str, Any] = {}

    def solve(self, model: Any, **kwargs: Any) -> Any:
        self.kwargs = kwargs
        time.sleep(self.seconds)
        status = self.status

        class _R:
            class solver:
                termination_condition = status

        return _R()


def test_capped_solve_gives_ipopt_its_wall_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    opt = _FakeOpt("ipopt", 0.0)
    opt.options["max_wall_time"] = 9999.0
    capped.capped_solve(opt, None, what="IPOPT")
    option = capped._option_for(opt)  # max_cpu_time on IPOPT older than 3.14
    assert option is not None
    assert 0.0 < opt.options[option] <= PYOMO_MAX_MINUTES * 60.0
    assert "timelimit" not in opt.kwargs


def test_capped_solve_gives_path_its_time_limit() -> None:
    opt = _FakeOpt("path", 0.0)
    opt.options["time_limit"] = 5.0
    capped.capped_solve(opt, None, what="PATH")
    assert opt.options["time_limit"] == 5.0  # already lower: kept


def test_capped_solve_stops_a_slow_solve(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    with pytest.raises(PyomoTimeCapExceeded, match="the end of IPOPT"):
        capped.capped_solve(_FakeOpt("ipopt", SLOW), None, what="IPOPT")


def test_capped_solve_stops_on_the_solver_time_limit() -> None:
    opt = _FakeOpt("ipopt", 0.0, status="maxTimeLimit")
    with pytest.raises(PyomoTimeCapExceeded, match="stopped on its time limit"):
        capped.capped_solve(opt, None, what="IPOPT")


def test_capped_solve_is_free_inside_exempt(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(MAX_ENV, str(TINY))
    opt = _FakeOpt("ipopt", SLOW)
    with time_cap.exempt():
        capped.capped_solve(opt, None, what="IPOPT")
    assert "max_wall_time" not in opt.options


@pytest.mark.needs_ipopt
def test_a_real_ipopt_gets_killed_past_its_limit() -> None:
    """The executable gets Pyomo's ``timelimit`` (a hard kill) and IPOPT's own
    time option; a tiny model just solves."""
    import pyomo.environ as pyo

    m = pyo.ConcreteModel()
    m.x = pyo.Var(initialize=0.0)
    m.c = pyo.Constraint(expr=m.x == 1.0)
    m.o = pyo.Objective(expr=0.0)
    opt = pyo.SolverFactory("ipopt")
    capped.capped_solve(opt, m, what="IPOPT")
    assert pyo.value(m.x) == pytest.approx(1.0)
    option = capped._option_for(opt)  # max_cpu_time on IPOPT older than 3.14
    assert option is not None
    assert 0.0 < opt.options[option] <= PYOMO_MAX_MINUTES * 60.0


def test_path_gets_a_time_limit() -> None:
    from equilibria.solver.path_capi import _with_time_limit

    assert (
        _with_time_limit("convergence_tolerance 1e-8") == "convergence_tolerance 1e-8"
    )
    with time_cap.pyomo_run("PATH"):
        out = _with_time_limit("convergence_tolerance 1e-8\ntime_limit 3600")
    lines = out.splitlines()
    assert lines[0] == "convergence_tolerance 1e-8"
    assert lines[-1].startswith("time_limit ")
    assert 0.0 < float(lines[-1].split()[1]) <= PYOMO_MAX_MINUTES * 60.0
    assert len(lines) == 2


class _FakeIpopt:
    name = "ipopt"

    def __init__(self, version):
        self._version = version
        self.options = {}

    def version(self):
        return self._version


@pytest.mark.parametrize(
    ("version", "option"),
    [
        ((3, 14, 19, 0), "max_wall_time"),
        ((3, 13, 2, 0), "max_cpu_time"),
        (None, "max_wall_time"),
    ],
)
def test_ipopt_gets_the_time_option_its_version_reads(version, option) -> None:
    from equilibria.solver.capped import limit_options

    opt = _FakeIpopt(version)
    limit_options(opt, 42.0)
    assert opt.options == {option: 42.0}
