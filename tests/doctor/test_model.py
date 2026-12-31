"""equilibria.doctor.check_model: the checks pass on a right model, and each one fails
when what it looks at is wrong."""

from __future__ import annotations

import dataclasses
import importlib.util
import shutil
from types import SimpleNamespace
from typing import Any

import pytest
from click.testing import CliRunner

import equilibria.gtap as door
from equilibria.cli import main
from equilibria.core.run_check import RunCheck
from equilibria.doctor import MISSING, OK, WARN, Check, cases, check_model, cli
from equilibria.doctor import model as checks

FOUR = ("calibration", "solution", "walras", "homogeneity")


def _status(found: list[Check]) -> dict[str, str]:
    return {c.name: c.status for c in found}


@pytest.fixture
def _jax() -> None:
    pytest.importorskip("jax")


@pytest.mark.usefixtures("_jax")
@pytest.mark.parametrize("model", ["gtap", "gtap6", "gtapcour", "simple_open"])
def test_a_right_model_passes_the_four(model: str) -> None:
    found = check_model(model)
    assert _status(found) == dict.fromkeys(FOUR, OK), found


@pytest.mark.usefixtures("_ipopt")
def test_simple_passes_the_four() -> None:
    found = check_model("horridge_simple")
    assert _status(found) == dict.fromkeys(FOUR, OK), found


@pytest.mark.usefixtures("_ipopt")
def test_a_dynamic_model_says_what_it_does_not_measure() -> None:
    found = check_model("manage")
    jax = importlib.util.find_spec("jax") is not None
    assert _status(found) == {
        "calibration": WARN, "solution": OK, "walras": OK, "homogeneity": WARN,
        "backends": OK if jax else WARN, "years": WARN,
    }, found  # fmt: skip
    assert all(c.detail.startswith("not measured") for c in found if c.status == WARN)


@pytest.mark.usefixtures("_ipopt")
def test_manage_looks_at_several_years_when_the_data_have_them() -> None:
    from equilibria.manage import load

    found = cases._manage_years(load("gha_gtap9_years"))
    assert (found.status, "2 years" in found.detail) == (OK, True), found


def _years(**wrong: Any) -> Check:
    good = RunCheck("2016", 1e-9, 1e5, "e_xp[a]", 1e-10, sign_changes=())
    model = SimpleNamespace(run_checks={"2016": dataclasses.replace(good, **wrong)})
    codes = {
        "2014": {"code": "not solved", "residual": 5.0},
        "2016": {"code": "optimal", "residual": 1e-10},
    }
    return checks.every_year(
        checks.Flight(SimpleNamespace(codes=codes, model=model)), "target"
    )


def test_one_wrong_year_fails_the_years() -> None:
    assert _years().status == OK
    for wrong in (
        {"worst_residual": 1e-3},
        {"gap": 1.0},
        {"gap": float("nan")},
        {"sign_changes": ("xp[a]",)},
    ):
        assert _years(**wrong).status == MISSING, wrong


def test_two_backends_at_two_points_fail() -> None:
    def ran(x: float) -> checks.Flight:
        model = SimpleNamespace(
            periods=("2015",),
            exogenous=lambda: frozenset(),
            var_names=lambda: ("xp", "walras"),
            values=lambda name, _p: {("a",): x if name == "xp" else x * 1e-11},
        )
        codes = {"2015": {"code": "optimal", "residual": 0.0}}
        return checks.Flight(SimpleNamespace(codes=codes, model=model))

    same = checks.same_point(ran(1.0), ran(1.0 + 1e-10), "A and B", skip={"walras"})
    assert same.status == OK
    moved = checks.same_point(ran(1.0), ran(1.1), "A and B", skip={"walras"})
    assert (moved.status, "xp[a]" in moved.detail) == (MISSING, True)


@pytest.fixture
def _ipopt() -> None:
    pyo = pytest.importorskip("pyomo.environ")
    if not pyo.SolverFactory("ipopt").available(exception_flag=False):
        pytest.skip("no ipopt")


@pytest.mark.usefixtures("_jax")
def test_gtap_data_that_do_not_balance_fail_the_calibration() -> None:
    """One export flow 1 % off: the solver still finds an equilibrium, so only the
    look before the solve sees it."""
    params = door.load("nus333")
    params.benchmark.vxsb["ROW", "MFG", "ROW"] *= 1.01
    found = {c.name: c for c in check_model("gtap", params)}
    assert found["calibration"].status == MISSING
    assert "MFG" in found["calibration"].detail
    assert found["solution"].status == OK


@pytest.mark.usefixtures("_jax")
def test_gtap6_data_that_do_not_balance_fail_the_calibration(monkeypatch) -> None:
    """One region's saving 2 % off after the load, which the load cannot see."""
    from equilibria.templates.gtap6 import data as gtap6

    data = gtap6.load_gtap6("gtap6_3x3")
    save = data.save.copy()
    save[save.argmax()] *= 1.02
    wrong = dataclasses.replace(data, save=save)
    monkeypatch.setattr(gtap6, "_load", lambda folder, dataset: wrong)
    found = check_model("gtap6", "gtap6_3x3")
    assert _status(found)["calibration"] == MISSING, found


def test_the_command_stops_on_a_folder_that_does_not_balance(tmp_path) -> None:
    """The user's own folder: a GTAP 6 base with one region's saving 2 % off."""
    from equilibria.babel.har import read_har, write_har
    from equilibria.gtap6 import load

    folder = load("gtap6_3x3").folder
    assert folder is not None
    for name in ("sets.har", "default.prm"):
        shutil.copy(folder / name, tmp_path)
    headers = read_har(folder / "basedata.har")
    flow = headers["SAVE"].array.copy()
    flow.flat[flow.argmax()] *= 1.02
    headers["SAVE"] = dataclasses.replace(headers["SAVE"], array=flow)
    write_har(tmp_path / "basedata.har", headers)
    r = CliRunner().invoke(main, ["doctor", "gtap6", str(tmp_path)])
    assert r.exit_code == 1
    assert "saving, depreciation" in " ".join(r.output.split())
    assert "Traceback" not in r.output


@pytest.mark.usefixtures("_jax")
def test_a_fixed_money_amount_fails_the_homogeneity(monkeypatch) -> None:
    """Foreign saving held in dollars while every price rises 10 %; the closure that
    fixes it in real terms (capFix) passes."""
    capfix = door.ClosureConfig.gtap_default(savf_flag="capFix")
    assert _status(check_model("gtap", "nus333", capfix))["homogeneity"] == OK
    recipe = door.gtap_static
    monkeypatch.setattr(
        door, "gtap_static", lambda *a, **k: recipe(*a, **k, trade_balance="nominal")
    )
    found = {c.name: c for c in check_model("gtap", "nus333", capfix)}
    assert found["calibration"].status == OK
    assert found["homogeneity"].status == MISSING, found["homogeneity"]


def _flight(code: str = "optimal", residual: float = 1e-9) -> checks.Flight:
    return checks.Flight(
        SimpleNamespace(
            codes={p: {"code": code, "residual": residual} for p in ("check", "shock")},
            model=SimpleNamespace(periods=("base", "check", "shock")),
        )
    )


def test_a_market_that_does_not_clear_fails_walras() -> None:
    for gap, status in ((1e-9, OK), (-1e-3, MISSING), (float("nan"), MISSING)):
        assert checks.walras(_flight(), "", lambda g=gap: (g, 100.0)).status == status


def test_a_shock_that_does_not_solve_is_not_a_pass() -> None:
    raised = checks.Flight(_flight().exercise, error="step_1 did not solve")
    for bad in (_flight(code="code 2"), raised):
        assert checks.solution(bad, "tariffs").status == MISSING
        assert checks.walras(bad, "", lambda: (0.0, 1.0)).status == MISSING
        one = {"pa": {(): 1.0}}
        assert checks.calibration(bad, 0.0, one, one).status == MISSING
        assert checks.homogeneity(bad, {}, {}, cases.GTAP).status == MISSING
    assert checks.solution(_flight(residual=1e-3), "tariffs").status == MISSING


def test_a_solve_that_moves_the_data_fails_the_calibration() -> None:
    base = {"xs": {("a",): 100.0, ("b",): 1.0}}
    moved = {"xs": {("a",): 100.0, ("b",): 1.1}}
    found = checks.calibration(_flight(), 0.0, base, moved)
    assert (found.status, "xs[b]" in found.detail) == (MISSING, True)
    assert checks.calibration(_flight(), float("nan"), base, base).status == MISSING


def test_homogeneity_compares_each_variable_with_its_own_class() -> None:
    before = {"pa": {("x",): 1.0, ("y",): 2.0}, "xp": {("x",): 5.0}}
    right = {"pa": {("x",): 1.1, ("y",): 2.2}, "xp": {("x",): 5.0}}
    assert checks.compare_scaled(before, right, cases.GTAP).status == OK
    stuck = {**right, "pa": {("x",): 1.1, ("y",): 2.0}}  # a price that did not move
    found = checks.compare_scaled(before, stuck, cases.GTAP)
    assert (found.status, "pa[y]" in found.detail) == (MISSING, True)
    for wrong in (5.5, float("nan")):  # a quantity that did, and one with no level
        moved = {**right, "xp": {("x",): wrong}}
        assert checks.compare_scaled(before, moved, cases.GTAP).status == MISSING
    assert checks.compare_scaled({}, {}, cases.GTAP).status == MISSING


def test_a_variable_of_no_class_is_reported() -> None:
    found = checks.compare_scaled({"new": {(): 1.0}}, {"new": {(): 1.0}}, cases.GTAP)
    assert (found.status, "new" in found.detail) == (WARN, True)


@pytest.mark.parametrize(
    "classes",
    [cases.GTAP, cases.GTAP6, cases.GTAPCOUR, cases.SIMPLE_OPEN, cases.HORRIDGE_SIMPLE],
)
def test_no_variable_is_both(classes: checks.Classes) -> None:
    assert not classes.nominal & classes.real


def test_every_door_has_its_checks() -> None:
    """A model with a public door is checked too."""
    from equilibria.core.door import DOORS

    assert {d.module.removeprefix("equilibria.") for d in DOORS} <= set(cases.CASES)
    with pytest.raises(ValueError, match="choose one of"):
        check_model("no_such_model")


def test_the_command_exits_1_when_a_check_fails(monkeypatch) -> None:
    for status, code in ((OK, 0), (WARN, 0), (MISSING, 1)):
        one = [Check("calibration", status, "detail")]
        monkeypatch.setattr(cli, "check_model", lambda model, data, one=one: one)
        r = CliRunner().invoke(main, ["doctor", "gtap", "nus333"])
        assert (r.exit_code, "calibration" in r.output) == (code, True)


@pytest.mark.parametrize("model", ["gtap", "gtap6", "simple_open"])
def test_the_command_names_data_it_does_not_find(model: str) -> None:
    r = CliRunner().invoke(main, ["doctor", model, "no_such_base"])
    assert r.exit_code == 1
    assert "no_such_base" in r.output
    assert "Traceback" not in r.output


def test_the_command_says_which_account_does_not_balance(tmp_path) -> None:
    from equilibria.templates.simple_open.template import SimpleOpenEconomy

    path = SimpleOpenEconomy().sam_path
    shutil.copy(path.parent / "closure.yaml", tmp_path)
    sam = path.read_text().splitlines()
    label, own, first, *rest = sam[1].split(",")
    sam[1] = ",".join([label, own, str(float(first or 0) + 1.0), *rest])
    (tmp_path / "sam.csv").write_text("\n".join(sam))
    r = CliRunner().invoke(main, ["doctor", "simple_open", str(tmp_path)])
    assert r.exit_code == 1
    assert "does not balance" in " ".join(r.output.split())
