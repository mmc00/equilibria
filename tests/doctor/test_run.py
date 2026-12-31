"""equilibria.doctor on a run: the same check the run made, with what to do."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from equilibria.core.run_check import RunCheck
from equilibria.doctor import MISSING, OK, WARN, Check, check_run, diagnose


def _run(*checks: RunCheck, codes: dict[str, str]) -> Any:
    return SimpleNamespace(
        codes={p: {"code": c, "residual": 0.0} for p, c in codes.items()},
        model=SimpleNamespace(run_checks={c.period: c for c in checks}),
    )


def _status(ex: Any) -> dict[str, str]:
    return {c.name: c.status for c in check_run(ex)}


def test_a_good_run() -> None:
    good = RunCheck("shock", 1e-10, 20.0, "eq_a[x]", 1e-12)
    ex = _run(good, codes={"base": "not solved", "shock": "optimal"})
    assert _status(ex) == {
        "shock: solver": OK,
        "shock: walras": OK,
        "shock: equations": OK,
        "shock: floors": OK,
    }


def test_the_wrong_40x10_point() -> None:
    bad = RunCheck("shock", 0.0081, 20.0, "eq_pvaeq[CAN,gas,shock]", 1.095,
                   ("pfa[CAN,NatRes,gas,shock]",))  # fmt: skip
    ex = _run(bad, codes={"shock": bad.problem or ""})
    by_name = {c.name: c for c in check_run(ex)}
    assert by_name["shock: walras"].status == MISSING
    assert by_name["shock: equations"].status == WARN
    assert "eq_pvaeq[CAN,gas,shock]" in by_name["shock: equations"].detail
    assert by_name["shock: floors"].status == WARN
    assert "pfa[CAN,NatRes,gas,shock]" in by_name["shock: floors"].detail
    assert by_name["shock: walras"].fix


def test_a_solver_failure_shows_without_a_check() -> None:
    ex = _run(codes={"shock": "code 2"})
    assert _status(ex) == {"shock: solver": MISSING}


def test_a_solver_failure_says_why_when_the_run_knows() -> None:
    ex = _run(codes={"shock": "code 2"})
    ex.codes["shock"]["why"] = "The solver is stuck on gas."
    assert [c.fix for c in check_run(ex)] == ["The solver is stuck on gas."]


def test_diagnose_prints_the_checks(capsys: pytest.CaptureFixture[str]) -> None:
    ex = _run(RunCheck("shock", 0.5, 20.0), codes={"shock": "walras off"})
    diagnose(ex)
    assert "walras" in capsys.readouterr().out


def test_an_exercise_that_did_not_run() -> None:
    with pytest.raises(RuntimeError, match="run the exercise first"):
        check_run(SimpleNamespace(codes=None, model=None))


def _signs(cells: tuple[str, ...] | None) -> dict[str, Check]:
    ran = _run(
        RunCheck("2016", 0.0, 1e5, sign_changes=cells), codes={"2016": "optimal"}
    )
    return {c.name: c for c in check_run(ran)}


def test_a_change_of_sign_names_the_cell() -> None:
    assert "2016: signs" not in _signs(None)
    assert _signs(())["2016: signs"].status == OK
    found = _signs(("xp[a-ele]",))["2016: signs"]
    assert (found.status, "xp[a-ele]" in found.detail) == (WARN, True)
    assert found.fix


def test_an_open_row_fails_a_model_with_no_corners() -> None:
    """Walras can hold with a row open, so it is not enough there."""
    corner = RunCheck("shock", 0.0, 1e5, "e_kstock[]", 2e4)
    assert corner.problem is None
    square = RunCheck("2015", 0.0, 1e5, "e_kstock[]", 2e4, every_row=True)
    assert square.problem is not None
    assert "e_kstock" in square.problem
    ran = _run(square, codes={"2015": square.problem})
    found = {c.name: c for c in check_run(ran)}
    assert found["2015: equations"].status == MISSING
    assert found["2015: walras"].status == OK
    nan = RunCheck("2015", 0.0, 1e5, "e_kstock[]", float("nan"), every_row=True)
    assert nan.problem is not None
