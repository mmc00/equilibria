"""results() of the manage door: 2014 against 2015 for every variable, a macro
summary, and a warning when a quantity or price changes sign."""

from __future__ import annotations

import logging

import pytest

from equilibria.core.exercise import Exercise
from equilibria.manage._results import SUMMARY, ManageResults, results
from equilibria.manage._shock import shock
from equilibria.templates.manage.closure import ManageClosureConfig
from equilibria.templates.manage.data import load_manage
from equilibria.templates.manage.recipe import manage_one_year
from equilibria.templates.manage.shocks import SHOCKS, manage_shock_year, shock_exercise
from equilibria.templates.manage.template import ManageTemplate

pytestmark = pytest.mark.needs_ipopt


@pytest.fixture(scope="module")
def ran() -> Exercise:
    """vat_up (one step, the fastest recorded shock) through the door."""
    data, s = load_manage(), SHOCKS["vat_up"]
    c = ManageClosureConfig.baseline().holding(s, data)
    ex = Exercise(
        ManageTemplate(dataset=data, closure=c),
        manage_shock_year(steps=s.steps),
        shock=shock(s, data, c),
    )
    ex.run()
    return ex


def test_tables_read_the_model(ran: Exercise) -> None:
    r = results(ran)
    assert isinstance(r, ManageResults)
    assert ran.model is not None
    assert set(r.tables) == set(ran.model.var_names())
    for name in ("rgdpmp", "xp"):
        want = ran.model.values(name, "2015")
        assert r.tables[name]["2015"].to_dict() == pytest.approx(
            {r.tables[name].index[i]: v for i, v in enumerate(want.values())}
        )


def test_summary_rows_and_pct(ran: Exercise) -> None:
    r = results(ran)
    assert set(r.summary.index.get_level_values(0)) == set(SUMMARY)
    for _, row in r.summary.iterrows():
        assert row["pct"] == pytest.approx(100 * (row["2015"] / row["2014"] - 1))


def test_door_equals_shock_exercise(ran: Exercise) -> None:
    old = shock_exercise("vat_up")
    old.run()
    a, b = results(ran).tables["xp"]["2015"], results(old).tables["xp"]["2015"]
    assert a.to_dict() == pytest.approx(b.to_dict(), rel=1e-9)


def test_sign_flips_warn(ran: Exercise, monkeypatch, caplog) -> None:  # noqa: ANN001
    monkeypatch.setattr(
        "equilibria.manage._results.sign_flips",
        lambda *a: [("xp", ("a-omf",), 1.0, -2.0)],
    )
    with caplog.at_level(logging.WARNING):
        results(ran)
    assert "Shock.steps" in caplog.text and "xp" in caplog.text


def test_before_run_raises() -> None:
    with pytest.raises(RuntimeError, match=r"ex\.run\(\)"):
        results(Exercise(ManageTemplate(), manage_one_year()))
