"""results() of the manage door: 2014 against 2015 for every variable, a macro
summary, and a warning when a quantity or price changes sign."""

from __future__ import annotations

import logging
import math

import pytest

from equilibria.core.exercise import Exercise
from equilibria.manage._results import SUMMARY, MANAGEResults, results
from equilibria.manage._shock import shock
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import load_manage
from equilibria.templates.manage.recipe import manage_one_year
from equilibria.templates.manage.shocks import SHOCKS, manage_shock_year, shock_exercise
from equilibria.templates.manage.template import MANAGE

pytestmark = pytest.mark.needs_ipopt


@pytest.fixture(scope="module")
def ran() -> Exercise:
    """vat_up (one step, the fastest recorded shock) through the door."""
    data, s = load_manage(), SHOCKS["vat_up"]
    c = MANAGEClosureConfig.baseline().holding(s, data)
    ex = Exercise(
        MANAGE(dataset=data, closure=c),
        manage_shock_year(steps=s.steps),
        shock=shock(s, data, c),
    )
    ex.run()
    return ex


def test_tables_read_the_model(ran: Exercise) -> None:
    r = results(ran)
    assert isinstance(r, MANAGEResults)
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


class _Years:
    """Three years of two variables, one cell of them 0 in 2014."""

    periods = ("2014", "2015", "2016")

    def __init__(self, scale: float = 1.0, **more: dict) -> None:
        cells = {
            "rgdpmp": {(): (100.0, 110.0, 121.0 * scale)},
            "xp": {("a",): (0.0, 1.0, 2.0), ("b",): (4.0, 5.0, -6.0)},
        }
        self.cells = {**cells, **more}

    def var_names(self) -> list[str]:
        return list(self.cells)

    def values(self, name: str, year: str) -> dict:
        i = self.periods.index(year)
        return {k: v[i] for k, v in self.cells[name].items()}

    def fixed_cells(self, name: str, year: str) -> tuple:
        return ()


class _Run:
    def __init__(self, model: _Years) -> None:
        self.model = model

    def require_solved(self) -> None: ...


def test_every_year_has_its_column(caplog) -> None:  # noqa: ANN001
    with caplog.at_level(logging.WARNING):
        r = results(_Run(_Years()))
    assert list(r.tables["xp"].columns) == ["2014", "2015", "2016", "pct"]
    assert r.summary.loc[("rgdpmp", "rgdpmp"), "pct"] == pytest.approx(21.0)
    assert math.isnan(r.tables["xp"].loc["a", "pct"])  # 0 in 2014
    # xp(b) turns negative from 2015 to 2016, a year after the first one solved
    assert "from 2015 to 2016" in caplog.text and "xp('b',)" in caplog.text


def test_against_is_the_gap_each_year() -> None:
    policy = _Years(scale=0.99, tEmiD0={(): (0.0, 1.0, 2.0)})
    gap = results(_Run(policy)).against(results(_Run(_Years())))
    assert list(gap.summary.columns) == ["2014", "2015", "2016"]
    assert gap.summary.loc[("rgdpmp", "rgdpmp")].tolist() == pytest.approx([0, 0, -1])
    assert "tEmiD0" not in gap.tables  # only the policy has it
    assert math.isnan(gap.tables["xp"].loc["a", "2014"])
    other = _Years(xp={("c",): (1.0, 1.0, 1.0)})
    with pytest.raises(ValueError, match="same cells"):
        results(_Run(other)).against(results(_Run(_Years())))


def test_before_run_raises() -> None:
    with pytest.raises(RuntimeError, match=r"ex\.run\(\)"):
        results(Exercise(MANAGE(), manage_one_year()))
