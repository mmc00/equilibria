"""MANAGE over several years in a row against GAMS's run of 2014-2030.

The run here stops in 2017 (about half a minute): 2016 is the first year with a
year before last (the price factor of the start point, the debt history) and
2017 the first with no public borrowing. ``MANAGE_LAST_YEAR=2030`` runs every
recorded year (about 3 minutes). The debt history, whose oldest term drops out
in 2029, is checked against GAMS's levels in every year up to 2030.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any, cast

import pyomo.environ as pyo
import pytest

from equilibria.compare.mapping import Mapping
from equilibria.compare.report import compare
from equilibria.compare.solution import Solution
from equilibria.core.exercise import Exercise
from equilibria.core.recipe import KindPlan, Period, Recipe, StepContext
from equilibria.sources import reference
from equilibria.templates.manage.blocks.funds import debt_weight
from equilibria.templates.manage.data import gams_levels
from equilibria.templates.manage.parity import families, gdx_solution, model_solution
from equilibria.templates.manage.recipe import manage_years
from equilibria.templates.manage.steps import advance_year
from equilibria.templates.manage.template import MANAGE

LAST = int(os.environ.get("MANAGE_LAST_YEAR", "2017"))
YEARS = [str(y) for y in range(2014, LAST + 1)]
# interest(2017): GAMS's own row e_FundG is off by 7e-9 there (0.7 % of FundG,
# within IPOPT's tolerance), which moves the rate by 1.3e-5; ours holds to 1e-15
LOOSE_IN_GAMS = {("interest", "2017", ()): 2e-5}


@pytest.fixture(scope="module")
def gdx() -> Path:
    run = reference(
        "gha_gtap9_years", "gams", form="mcp", task="baseline", year=2030,
        mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / "GHA_BaU.gdx"


@pytest.fixture(scope="module")
def run(gdx: Path) -> tuple[Any, dict[str, Any]]:
    exercise = Exercise(MANAGE(bau_path=gdx), manage_years(LAST))
    codes = exercise.run()
    return exercise.model, codes


def test_every_year_solves(run) -> None:  # noqa: ANN001
    _, codes = run
    assert {y: codes[y]["code"] for y in YEARS[1:]} == dict.fromkeys(
        YEARS[1:], "optimal"
    )


@pytest.fixture(scope="module")
def solutions(run, gdx: Path) -> tuple[Solution, Solution]:  # noqa: ANN001
    model, _ = run
    a = model_solution(model, gdx, years=YEARS)
    b = gdx_solution(gdx, [n for n in families(model) if n != "dummy"])
    return a, b


@pytest.fixture(scope="module")
def mapping() -> Mapping:
    """The one-year map less ``dummy``, GAMS's objective, which has one record
    for the whole run."""
    full = Mapping.builtin("manage")
    return replace(
        full,
        variables=tuple(v for v in full.variables if v.name != "dummy"),
        cell_exclusions=tuple(e for e in full.cell_exclusions if e.variable != "dummy"),
    )


@pytest.mark.parametrize("year", YEARS)
def test_matches_gams(solutions, mapping: Mapping, year: str) -> None:  # noqa: ANN001
    a, b = (
        replace(
            sol,
            levels={
                n: {k: v for k, v in cells.items() if k[0] == year}
                for n, cells in sol.levels.items()
            },
        )
        for sol in solutions
    )
    report = compare(a, b, mapping, reference="b")
    assert report.periods_compared == [year]
    o = report.overall
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    off = {
        (var, *s["max_cell"]): s["cells"] - s["passed"]
        for var, s in report.summary.items()
        if s["passed"] != s["cells"]
    }
    known = {c: 1 for c in LOOSE_IN_GAMS if c[1] == year}
    assert off in ({}, known), off
    for (var, _, key), tol in LOOSE_IN_GAMS.items():
        if (var, year, key) in known:
            got, want = (s.levels[var][(year, key)] for s in (a, b))
            assert got == pytest.approx(want, rel=tol)


@pytest.mark.skipif(LAST < 2017, reason="needs 2017")
def test_the_2017_rate_is_exact_here(run) -> None:  # noqa: ANN001
    """The row that sets the rate holds far tighter in ours than the gap."""
    model, _ = run
    rows = model.pyomo.find_component("e_FundG_con")
    (index,) = [i for i in rows if (i if isinstance(i, tuple) else (i,))[-1] == "2017"]
    residual = pyo.value(rows[index].body) - pyo.value(rows[index].upper)
    assert abs(residual) < 1e-6 * model.value("FundG", (), "2017")


def test_debt_history_is_gams_in_every_year(gdx: Path) -> None:
    """``debt_weight`` over GAMS's own levels gives GAMS's average interest in
    each year to 2030, the foreign debt of 2014 out of it from 2029."""
    years = MANAGE(bau_path=gdx).data().years
    assert years == tuple(str(y) for y in range(2014, 2031))
    levels = {y: {n.lower(): c for n, c in gams_levels(gdx, y).items()} for y in years}
    for i in (("h-hhold",), ("w-ww_world",)):
        for t, year in enumerate(years[1:], start=1):
            total = paid = 0.0
            for s, past in enumerate(years[:t]):
                at = levels[past]
                w = debt_weight(at["debtnew"].get(i, 0.0), at["rdebtstk"][i], t - s)
                total += w
                paid += w * at["interest"][()] * at["riskprem"][i]
            assert paid / total == pytest.approx(
                levels[year]["avgdebtint"][i], rel=1e-6
            ), (i, year)
    oldest = levels["2014"]
    new, repaid = (oldest[n][("w-ww_world",)] for n in ("debtnew", "rdebtstk"))
    assert debt_weight(new, repaid, 14) > 0 == debt_weight(new, repaid, 15)


def test_a_missing_year_is_an_error(gdx: Path) -> None:
    """A gap between two years, and a year the data do not have. The step fails
    before it reads the model, so none is built."""
    with pytest.raises(ValueError, match="a year after 2014"):
        manage_years(2014)
    template = MANAGE(bau_path=gdx)

    def step(*years: str) -> None:
        periods = tuple(
            Period(y, "step" if k else "calibrate") for k, y in enumerate(years)
        )
        plans = {"calibrate": KindPlan(), "step": KindPlan(before=(advance_year,))}
        recipe = Recipe(periods=periods, plans=plans)
        advance_year(
            StepContext(
                model=cast("Any", None),
                template=template,
                recipe=recipe,
                period=periods[-1],
                prior=periods[0],
            )
        )

    with pytest.raises(ValueError, match="2016 does not follow 2014"):
        step("2014", "2016")
    with pytest.raises(ValueError, match="2031 is not a year of the data"):
        step("2030", "2031")
