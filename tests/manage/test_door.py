"""``equilibria.manage`` re-exports the existing MANAGE pieces, the same objects, and
satisfies the door contract (ADR-0012)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

import equilibria.manage as manage
from equilibria.core.door import DOORS, PENDING, DoorSpec, check_door


def test_manage_is_a_door() -> None:
    spec = DoorSpec(
        "equilibria.manage", "ManageTemplate", "manage_one_year", "manage_default"
    )
    assert spec in DOORS
    assert check_door(spec) == []
    assert not any("ManageTemplate" in k for k in PENDING)


def test_same_objects() -> None:
    from equilibria.core.exercise import Exercise
    from equilibria.templates.manage.recipe import manage_one_year
    from equilibria.templates.manage.shocks import (
        SHOCKS,
        manage_shock_year,
        shock_exercise,
    )
    from equilibria.templates.manage.template import ManageTemplate

    want = {
        "Exercise": Exercise,
        "ManageTemplate": ManageTemplate,
        "SHOCKS": SHOCKS,
        "manage_one_year": manage_one_year,
        "manage_shock_year": manage_shock_year,
        "shock_exercise": shock_exercise,
    }
    for name, obj in want.items():
        assert getattr(manage, name) is obj, name
    assert {"ClosureConfig", "ManageResults", "load", "results"} <= set(manage.__all__)
    assert set(want) <= set(manage.__all__)


def test_closure_config_is_descriptive() -> None:
    cc = manage.ClosureConfig.manage_default(name="mine")
    assert isinstance(cc, manage.ClosureConfig)
    assert cc.name == "mine"


def test_results_before_run_raises() -> None:
    ex = SimpleNamespace(model=None, codes=None)
    with pytest.raises(RuntimeError, match="run the exercise first"):
        manage.results(ex)


def test_results_reads_each_period() -> None:
    class Model:
        def var_names(self) -> tuple[str, ...]:
            return ("x", "s")

        def values(self, name: str, period: str) -> dict[tuple, float]:
            base = {"2014": 1.0, "2015": 2.0}[period]
            if name == "s":
                return {(): base}
            return {("a", "u"): base, ("b", "u"): base * 3}

    ex = SimpleNamespace(
        model=Model(),
        codes={
            "2014": {"code": None, "residual": 0.0},
            "2015": {"code": "optimal", "residual": 1e-9},
        },
        recipe=SimpleNamespace(names=("2014", "2015")),
    )
    r = manage.results(ex)
    assert list(r.tables["x"].columns) == ["2014", "2015"]
    assert r.tables["x"].loc[("b", "u"), "2015"] == 6.0
    assert r.tables["s"].iloc[0]["2014"] == 1.0
    assert list(r.summary.index) == ["2014", "2015"]
    assert r.summary.loc["2015", "code"] == "optimal"


def test_load_reads_the_recorded_run() -> None:
    data = manage.load()
    assert "BOT" in {k.upper() for k in data.base}  # a MANAGE variable
    with pytest.raises(FileNotFoundError, match="GHA_BaU.gdx"):
        manage.load("/nonexistent/folder")
