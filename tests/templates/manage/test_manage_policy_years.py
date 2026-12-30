"""A policy over several years with real GDP free (GAMS's task Simulation).

The shock starts in 2016 and stays. The run here stops in 2016 for the VAT and
in 2018 for agriculture: the first year with no public borrowing, where the rows
also hold at minus the interest rate and the run must take the positive one;
``MANAGE_LAST_YEAR=2030`` runs every recorded year (about 3 minutes a shock).
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from equilibria.compare.mapping import Mapping
from equilibria.compare.report import compare
from equilibria.sources import reference
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import load_bau
from equilibria.templates.manage.parity import families, gdx_solution, model_solution
from equilibria.templates.manage.shocks import (
    SHOCKS,
    Change,
    Shock,
    cell,
    manage_policy_years,
    policy_exercise,
)
from equilibria.templates.manage.template import MANAGE

LAST = os.environ.get("MANAGE_LAST_YEAR")
RUNS = {"vat_up": LAST or "2016", "agri_labour": LAST or "2018"}


@pytest.fixture(scope="module")
def bau() -> Path:
    run = reference(
        "gha_gtap9_years", "gams", form="mcp", task="baseline", year=2030,
        mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / "GHA_BaU.gdx"


def _gams(shock: str) -> Path:
    run = reference(
        "gha_gtap9_policy_years", "gams", form="mcp", task="simulation",
        shock=f"{shock}_2016", year=2030, mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / f"GHA_{shock}_2016.gdx"


@pytest.mark.parametrize("shock", RUNS)
def test_policy_matches_gams(shock: str, bau: Path) -> None:
    last = RUNS[shock]
    exercise = policy_exercise(SHOCKS[shock], 2016, last, MANAGE(bau_path=bau))
    codes: dict[str, Any] = exercise.run()
    years = [str(y) for y in range(2014, int(last) + 1)]
    assert {codes[y]["code"] for y in years[1:]} == {"optimal"}
    model: Any = exercise.model
    gdx = _gams(shock)
    a = model_solution(model, gdx, years=years)
    b = gdx_solution(gdx, [n for n in families(model) if n != "dummy"])
    keep = set(years)
    b = replace(
        b,
        levels={
            n: {k: v for k, v in cells.items() if k[0] in keep}
            for n, cells in b.levels.items()
        },
    )
    full = Mapping.builtin("manage")
    mapping = replace(
        full,
        variables=tuple(v for v in full.variables if v.name != "dummy"),
        cell_exclusions=tuple(e for e in full.cell_exclusions if e.variable != "dummy"),
    )
    report = compare(a, b, mapping, reference="b")
    o = report.overall
    assert report.periods_compared == years
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    off = {
        (var, *s["max_cell"])
        for var, s in report.summary.items()
        if s["passed"] != s["cells"]
    }
    assert not off, off
    # the policy moves GDP away from the baseline's target, from 2016 on
    target = {k: v[()] for k, v in ((y, _gdp(bau, y)) for y in years)}
    assert model.value("rgdpmp", (), "2015") == pytest.approx(target["2015"], rel=1e-7)
    gap = model.value("rgdpmp", (), "2016") / target["2016"] - 1
    assert gap == pytest.approx(
        {"vat_up": -0.0104, "agri_labour": 0.0037}[shock], abs=1e-4
    )


def _gdp(bau: Path, year: str) -> dict[tuple, float]:
    from equilibria.templates.manage.data import gams_levels

    return gams_levels(bau, year)["rgdpmp"]


def test_the_simulation_closure_swaps_one_pair(bau: Path) -> None:
    """GDP free, labour productivity fixed at the baseline's level, and no other
    change: the same swap as between GAMS's two runs."""
    data = load_bau(bau)
    ours, base = data.simulation(), data
    gams = load_bau(_gams("vat_up"))
    for year in ("2016", "2030"):
        before = {(n, k) for n, c in base.fixed_in(year).items() for k in c}
        after = {(n, k) for n, c in ours.fixed_in(year).items() for k in c}
        assert before - after == {("rgdpmp", ())}
        assert after - before == {("chixFacL", ())}
        assert after == {(n, k) for n, c in gams.fixed_in(year).items() for k in c}


def test_policy_errors(bau: Path) -> None:
    with pytest.raises(ValueError, match="start = 2014"):
        manage_policy_years(2014, 2017)
    with pytest.raises(ValueError, match="start = 2018"):
        manage_policy_years(2018, 2017)
    lost = Shock("productivity", (Change("chixFacL", cell(), add=0.01),))
    with pytest.raises(ValueError, match="chixFacL takes the baseline's level"):
        policy_exercise(lost, 2016, 2017, MANAGE(bau_path=bau))


def test_simulation_is_a_closure() -> None:
    assert MANAGE().gdp_free() is False
    assert MANAGE(closure=MANAGEClosureConfig.baseline()).gdp_free() is False
    template = MANAGE(closure=MANAGEClosureConfig.simulation())
    assert template.gdp_free() is True
    assert template.data().closure_cells["chixFacL"].keys() == {()}


@pytest.mark.parametrize(
    ("change", "says"),
    [
        (Change("tvatd0", cell(), add=0.02), "did you mean tVatD0"),
        (Change("tImp", lambda _data: (), scale=0.8), "reaches no cell"),
        (Change("rgdpmp", cell(), scale=1.01), "leaves free"),
    ],
)
def test_a_wrong_shock_stops_before_the_build(
    change: Change, says: str, bau: Path
) -> None:
    with pytest.raises(ValueError, match=says):
        policy_exercise(Shock("x", (change,)), 2016, 2016, MANAGE(bau_path=bau))
