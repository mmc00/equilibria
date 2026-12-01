"""SIMPLE under its recipe: base -> check -> shock (design Tasks 6 and 7)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pyomo.environ as pyo
import pytest

from equilibria.core.exercise import Exercise
from equilibria.templates.horridge_simple.recipe import simple_static
from equilibria.templates.horridge_simple.steps import POST_SOLVE
from equilibria.templates.horridge_simple.template import HorridgeSimple, run_exercise

PERIODS = ("base", "check", "shock")


def counting_ipopt(log_dir: Path, iterations: list[dict]) -> Any:
    """IPOPT as the recipe's solver, recording each solve's iteration table:
    ``{"n": iterations, "inf_pr0": primal infeasibility at the start,
    "step": the largest Newton step ||d||}``."""

    def solve(period_model: Any) -> str:
        model = period_model.pyomo
        if not list(model.component_data_objects(pyo.Objective, active=True)):
            model.add_component("_obj", pyo.Objective(expr=0.0))
        opt = pyo.SolverFactory("ipopt")
        opt.options["tol"] = 1e-10
        opt.options["constr_viol_tol"] = 1e-10
        log = log_dir / f"ipopt_{len(iterations)}.log"
        res = opt.solve(model, load_solutions=False, logfile=str(log))
        text = log.read_text()
        found = re.search(r"Number of Iterations\.*:\s*(\d+)", text)
        assert found, text[-2000:]
        table = re.findall(r"^\s*(\d+)r?\s+\S+\s+(\S+)\s+\S+\s+\S+\s+(\S+)", text, re.M)
        iterations.append(
            {
                "n": int(found.group(1)),
                "inf_pr0": float(table[0][1]),
                "step": max(float(d) for _, _, d in table),
            }
        )
        model.solutions.load_from(res)
        return str(res.solver.termination_condition)

    return solve


@pytest.fixture(scope="module")
def prod_fixcap(tmp_path_factory) -> tuple[Any, list[dict]]:  # noqa: ANN001
    iterations: list[dict] = []
    solver = counting_ipopt(tmp_path_factory.mktemp("ipopt"), iterations)
    return run_exercise("horridge_simple", "prod_fixcap", solver=solver), iterations


def test_check_solves_in_zero_iterations(prod_fixcap) -> None:  # noqa: ANN001
    """The base is the check's solution: IPOPT starts feasible and takes no
    Newton step. (IPOPT still reports one iteration: its bound multipliers
    start at 1, a dual infeasibility of 1 at iteration 0, and one iteration of
    zero length resets them.)"""
    ex, iterations = prod_fixcap
    assert ex.codes["check"]["code"] == "optimal"
    assert ex.codes["shock"]["code"] == "optimal"
    check, shock = iterations[:2]  # then the xgdp path's solves
    assert check["inf_pr0"] < 1e-12
    assert check["step"] < 1e-12
    assert check["n"] <= 1
    assert shock["step"] > 1e-3  # the shock moves the point


def test_check_replicates_the_base(prod_fixcap) -> None:  # noqa: ANN001
    m = prod_fixcap[0].model
    for name, key in m.cells("check"):
        assert m.value(name, key, "check") == pytest.approx(
            m.value(name, key, "base"), rel=1e-12, abs=1e-12
        ), (name, key)


def test_shock_changes_only_the_shock_period(prod_fixcap) -> None:  # noqa: ANN001
    """afac("Labor","srv") = -10: AFAC 0.9 in shock only; every other fixed
    cell keeps its base level in every period."""
    m = prod_fixcap[0].model
    for p in ("base", "check"):
        assert m.value("AFAC", ("Labor", "srv"), p) == 1.0
    assert m.value("AFAC", ("Labor", "srv"), "shock") == pytest.approx(0.9, 1e-15)
    for name, key in m.exogenous():
        if (name, key) == ("AFAC", ("Labor", "srv")) or name in POST_SOLVE:
            continue
        base = m.value(name, key, "base")
        assert [m.value(name, key, p) for p in PERIODS] == [base] * 3, (name, key)
    # and the economy moved: output of srv, endogenous, differs in shock only
    z = [m.value("XT", ("out", "srv"), p) for p in PERIODS]
    assert z[0] == z[1] != z[2]


def _exercise(shock: dict) -> Exercise:
    return Exercise(HorridgeSimple(closure="fixcap"), simple_static(), shock=shock)


def test_a_no_op_shock_raises() -> None:
    with pytest.raises(ValueError, match="changes nothing"):
        _exercise({"AFAC": {("Labor", "srv"): 0.0}}).run()


def test_an_empty_shock_raises() -> None:
    with pytest.raises(ValueError, match="changes nothing"):
        _exercise({}).run()


def test_a_shock_on_an_endogenous_variable_raises() -> None:
    with pytest.raises(ValueError, match="endogenous"):
        _exercise({"GDPINC": 10.0}).run()


def test_a_shock_on_a_swapped_cell_raises() -> None:
    """Under fixcap, ffac(Capital, i) is endogenous (swapped for xfac)."""
    with pytest.raises(ValueError, match="endogenous"):
        _exercise({"FFAC": {("Capital", "srv"): 5.0}}).run()


def test_a_non_uniform_ffac_shock_raises() -> None:
    """XFAC_I is the plain sum of XT(f,i) (Decision 6): exact only while every
    industry pays one price for a factor, so FFAC(f, i) may move only
    uniformly over IND."""
    ex = Exercise(HorridgeSimple(closure="mobcap"), simple_static(),
                  shock={"FFAC": {("Labor", "srv"): 5.0}})  # fmt: skip
    with pytest.raises(ValueError, match="uniform over IND"):
        ex.run()
    ex = Exercise(HorridgeSimple(closure="mobcap"), simple_static(),
                  shock={"FFAC": {("Labor", i): 5.0 + k for k, i in
                                  enumerate(("agr", "min", "mnf", "rsd", "srv"))}})  # fmt: skip
    with pytest.raises(ValueError, match="uniform over IND"):
        ex.run()


def test_a_uniform_ffac_shock_runs() -> None:
    inds = ("agr", "min", "mnf", "rsd", "srv")
    ex = Exercise(HorridgeSimple(closure="mobcap"), simple_static(xgdp_points=2),
                  shock={"FFAC": {("Labor", i): 5.0 for i in inds}})  # fmt: skip
    codes = ex.run()
    assert codes["shock"]["code"] == "optimal"


def test_the_family_backend_is_not_there_yet() -> None:
    with pytest.raises(ValueError, match="port-to-jax"):
        HorridgeSimple(backend="family")
