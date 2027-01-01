"""Old and new capital (GAMS's ``vintages on``) against GAMS's run of 2014-2030
(``data/manage/gha_gtap9_vintages``).

The run here stops in 2016, the second solved year: the first where last year's new
capital joins the old one and the shares of the old tree move. ``MANAGE_LAST_YEAR=2030``
compares every recorded year, on JAX: Pyomo passes its 3 minutes before 2030. The policy is in ``tests/family/test_manage_family.py``.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tests.templates.manage.test_manage_ghg_target import off_gams

from equilibria.manage import MANAGE, Exercise, load, manage_years, results
from equilibria.sources import reference
from equilibria.templates.manage.calibration import calibrate
from equilibria.templates.manage.data import MANAGEData
from equilibria.templates.manage.vintages import split, split_key

LAST = int(os.environ.get("MANAGE_LAST_YEAR") or 2016)
BACKEND = "pyomo" if LAST <= 2020 else "family"
# GAMS's own rows are loose there, and every other cell agrees:
# - interest(2018): e_FundG with almost no public borrowing (LOOSE_IN_GAMS of
#   test_manage_years);
# - xfacNew of a-p_c in 2020: the activity needs 0.2 % more than its old capital, and
#   GAMS uses 4e-8 less than all of it, which is 2.5e-5 of the little new one.
LOOSE_IN_GAMS = {("interest", "2018"), ("xfacNew", "2020")}


@pytest.fixture(scope="module")
def data() -> MANAGEData:
    return load("gha_gtap9_vintages")


@pytest.fixture(scope="module")
def gdx() -> Path:
    return (
        reference("gha_gtap9_vintages", "gams", task="baseline", year=2030)
        / "GHA_BaU.gdx"
    )


@pytest.fixture(scope="module")
def run(data: MANAGEData) -> Any:
    exercise = Exercise(MANAGE(dataset=data, backend=BACKEND), manage_years(LAST))
    exercise.run()
    exercise.require_solved()
    return exercise


def test_the_data_say_it_has_two_capitals(data: MANAGEData) -> None:
    assert data.vintages and not load("gha_gtap9_years").vintages
    # one name for each capital, with GAMS's index empty in both
    assert {k[-1] for k in data.params["p_sigmaXFac"]} == {""}
    assert {k[-1] for k in data.params["p_sigmaXFacNew"]} == {""}


@pytest.mark.needs_ipopt
def test_every_year_matches_gams(run: Any, gdx: Path) -> None:
    years = [str(y) for y in range(2014, LAST + 1)]
    off = off_gams(run.model, gdx, years)
    assert {c[:2] for c in off} <= LOOSE_IN_GAMS, off


@pytest.mark.needs_ipopt
def test_old_capital_stays_and_new_capital_moves(run: Any) -> None:
    """What the map leaves out, and the market: the activity that shrinks leaves old
    capital idle at a lower rent and buys no new one; the others use all of it."""
    m = run.model
    for year in m.periods[1:]:
        rrat, trent = m.values("rrat", year), m.value("trent", (), year)
        rent = m.values("pxfac_preTax", year)
        old, new = m.values("xfac", year), m.values("xfacNew", year)
        index, same = m.values("pxfacIndNew", year), m.values("pxfacInd", year)
        for k, v in index.items():
            if k[0] in ("ener", "ener_gasoil", "ener_fossil"):
                assert v == pytest.approx(same[k], rel=1e-12)
        idle = {a for (a,), r in rrat.items() if 0 < r < 0.99}
        assert "a-omf" in idle if year == "2015" else True
        for (a,), r in rrat.items():
            if r == 0:  # no capital
                continue
            k = ("f-Capital", a)
            if a in idle:
                assert rent[k] < trent and abs(new[k]) < 1e-6 * old[k]
            elif new[k] > 1e-3 * old[k]:
                assert rent[k] == pytest.approx(trent, rel=1e-6)
    assert set(m.values("xfacNew", "2014").values()) == {0.0}


@pytest.mark.needs_ipopt
def test_old_capital_is_last_years_less_depreciation(run: Any) -> None:
    m = run.model
    old, new = m.values("xfac", "2015"), m.values("xfacNew", "2015")
    lost, start = m.values("deprA", "2016"), m.values("oldCap", "2016")
    k = ("f-Capital", "a-obs")
    assert start[("a-obs",)] == pytest.approx(
        (old[k] + new[k]) * (1 - lost[("a-obs",)]), rel=1e-12
    )
    assert "xfacNew" in results(run).tables


def test_split_gives_each_capital_its_name() -> None:
    cells: dict[tuple[str, ...], float] = {
        ("n", "a", "Old", "2015"): 1.0,
        ("n", "a", "New", "2015"): 2.0,
    }
    assert split({"xfac": cells, "xp": {("a",): 3.0}}) == {
        "xfac": {("n", "a", "", "2015"): 1.0},
        "xfacNew": {("n", "a", "", "2015"): 2.0},
        "xp": {("a",): 3.0},
    }
    with pytest.raises(ValueError, match="Old or New expected"):
        split_key("xfac", ("n", "a", "middle"))


@pytest.mark.parametrize(
    ("switch", "value", "says"),
    [
        ("ifVintUpdate", 0.0, "updateOldVintage is off"),
        ("ifSectSpecInv", 1.0, "sectSpecInv is on"),
    ],
)
def test_what_is_not_written_is_an_error(
    data: MANAGEData, switch: str, value: float, says: str
) -> None:
    name = next((n for n in data.params if n.lower() == switch.lower()), switch)
    other = replace(data, params={**data.params, name: {(): value}})
    with pytest.raises(NotImplementedError, match=says):
        calibrate(other)
