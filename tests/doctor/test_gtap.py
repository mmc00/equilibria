"""equilibria.doctor.check_gtap: the four checks pass on a right model, and each one
fails when what it looks at is wrong."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import equilibria.gtap as door
from equilibria.cli import main
from equilibria.doctor import MISSING, OK, WARN, check_gtap
from equilibria.doctor import gtap as checks


def _status(found: list[Any]) -> dict[str, str]:
    return {c.name: c.status for c in found}


@pytest.fixture
def _jax() -> None:
    pytest.importorskip("jax")


@pytest.mark.usefixtures("_jax")
def test_a_right_model_passes_the_four() -> None:
    found = check_gtap("nus333")
    assert _status(found) == dict.fromkeys(
        ("calibration", "solution", "walras", "homogeneity"), OK
    ), found


@pytest.mark.usefixtures("_jax")
def test_data_that_do_not_balance_fail_the_calibration() -> None:
    """One export flow 1 % off: the solver still finds an equilibrium, so only the
    look before the solve sees it."""
    params = door.load("nus333")
    params.benchmark.vxsb["ROW", "MFG", "ROW"] *= 1.01
    found = {c.name: c for c in check_gtap(params)}
    assert found["calibration"].status == MISSING
    assert "MFG" in found["calibration"].detail
    assert found["solution"].status == OK


@pytest.mark.usefixtures("_jax")
def test_a_fixed_money_amount_fails_the_homogeneity(monkeypatch) -> None:
    """Foreign saving held in dollars while every price rises 10 %; the closure that
    fixes it in real terms (capFix) passes."""
    capfix = door.ClosureConfig.gtap_default(savf_flag="capFix")
    assert _status(check_gtap("nus333", capfix))["homogeneity"] == OK
    recipe = door.gtap_static
    monkeypatch.setattr(
        door, "gtap_static", lambda *a, **k: recipe(*a, **k, trade_balance="nominal")
    )
    found = {c.name: c for c in check_gtap("nus333", capfix)}
    assert found["calibration"].status == OK
    assert found["homogeneity"].status == MISSING, found["homogeneity"]


def _solved(walras: float, code: str = "optimal", residual: float = 1e-9) -> Any:
    model = SimpleNamespace(
        value=lambda name, index, period: walras,
        values=lambda name, period: {("a",): 60.0, ("b",): 40.0},
    )
    return SimpleNamespace(
        codes={"shock": {"code": code, "residual": residual}}, model=model
    )


def test_a_market_that_does_not_clear_fails_walras() -> None:
    assert checks._walras(_solved(1e-9)).status == OK
    assert checks._walras(_solved(-1e-3)).status == MISSING
    assert checks._walras(_solved(float("nan"))).status == MISSING


def test_a_shock_that_does_not_solve_is_not_a_pass() -> None:
    ex = _solved(0.0, code="code 2")
    assert checks._solution(ex).status == MISSING
    assert "shock_steps" in checks._solution(ex).fix
    assert checks._walras(ex).status == MISSING
    assert checks._solution(_solved(0.0, residual=1e-3)).status == MISSING


def test_homogeneity_compares_each_variable_with_its_own_class() -> None:
    before = {"pa": {("x",): 1.0, ("y",): 2.0}, "xa": {}, "xp": {("x",): 5.0}}
    before.pop("xa")
    right = {"pa": {("x",): 1.1, ("y",): 2.2}, "xp": {("x",): 5.0}}
    assert checks._compare_scaled(before, right).status == OK
    stuck = {**right, "pa": {("x",): 1.1, ("y",): 2.0}}  # a price that did not move
    found = checks._compare_scaled(before, stuck)
    assert (found.status, "pa['y']" in found.detail) == (MISSING, True)
    moved = {**right, "xp": {("x",): 5.5}}  # a quantity that did
    assert checks._compare_scaled(before, moved).status == MISSING
    lost = {**right, "xp": {("x",): float("nan")}}
    assert checks._compare_scaled(before, lost).status == MISSING


def test_a_variable_of_no_class_is_reported() -> None:
    found = checks._compare_scaled({"new": {(): 1.0}}, {"new": {(): 1.0}})
    assert (found.status, "new" in found.detail) == (WARN, True)
    assert not checks.NOMINAL & checks.REAL


def test_the_command_exits_1_when_a_check_fails(monkeypatch) -> None:
    for status, code in ((OK, 0), (WARN, 0), (MISSING, 1)):
        one = [checks.Check("calibration", status, "detail")]
        monkeypatch.setattr(checks, "check_gtap", lambda data, one=one: one)
        r = CliRunner().invoke(main, ["doctor", "--gtap", "nus333"])
        assert (r.exit_code, "calibration" in r.output) == (code, True)


def test_the_command_names_data_it_does_not_find() -> None:
    r = CliRunner().invoke(main, ["doctor", "--gtap", "no_such_base"])
    assert r.exit_code == 1
    assert "no_such_base" in r.output
