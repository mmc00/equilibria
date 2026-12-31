"""Your own GDP, population and depreciation (``equilibria.manage.project``) against GAMS
run with the same ones (``data/manage/gha_gtap9_projections``, ``gha_gtap9_depreciation``).

``MANAGE_LAST_YEAR=2030`` compares every year; the default stops at 2016, the
first year with a new population and a policy."""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from equilibria.compare.mapping import Mapping
from equilibria.compare.report import compare
from equilibria.manage import (
    MANAGE,
    SHOCKS,
    Change,
    Exercise,
    Shock,
    load,
    manage_years,
    policy_exercise,
    project,
)
from equilibria.sources import reference
from equilibria.templates.manage.data import MANAGEData, load_bau
from equilibria.templates.manage.parity import (
    YEARLESS,
    families,
    gdx_solution,
    model_solution,
)
from equilibria.templates.manage.projection import Projection
from equilibria.templates.manage.shocks import target_exercise

LAST = int(os.environ.get("MANAGE_LAST_YEAR") or 2016)
KEY: dict[str, Any] = {"form": "mcp", "projection": "other_growth", "year": 2030}
# other_growth.inc
GDP = {2015: 3.0, 2016: 5.0, 2017: 4.0, 2020: 2.5}
PEOPLE = {2016: 2.0, 2017: {"PLT15": 1.0, "P1564": 3.0, "P65UP": 4.0}}


@pytest.fixture(scope="module")
def data() -> MANAGEData:
    return project(load("gha_gtap9_years"), gdp_growth=GDP, population_growth=PEOPLE)


@pytest.fixture(scope="module")
def gams() -> Path:
    run = reference("gha_gtap9_projections", "gams", task="baseline", **KEY)
    return run / "GHA_BaU.gdx"


@pytest.fixture(scope="module")
def baseline(data: MANAGEData) -> Any:
    exercise = Exercise(MANAGE(dataset=data), manage_years(LAST))
    exercise.run()
    exercise.require_solved()
    return exercise


def _off(model: Any, gdx: Path) -> set:
    """The variables with a cell off GAMS's, in any year."""
    full = Mapping.builtin("manage")
    mapping = replace(
        full,
        variables=tuple(v for v in full.variables if v.name not in YEARLESS),
        cell_exclusions=tuple(
            e for e in full.cell_exclusions if e.variable not in YEARLESS
        ),
    )
    names = [n for n in families(model) if n not in YEARLESS]
    ours = model_solution(model, gdx, years=model.periods)
    theirs = gdx_solution(gdx, names)
    keep = set(model.periods)
    theirs = replace(
        theirs,
        levels={
            n: {k: v for k, v in cells.items() if k[0] in keep}
            for n, cells in theirs.levels.items()
        },
    )
    report = compare(ours, theirs, mapping, reference="b")
    o = report.overall
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    assert report.periods_compared == list(model.periods)
    return {
        (v, *s["max_cell"]) for v, s in report.summary.items()
        if s["passed"] != s["cells"]
    }  # fmt: skip


def test_what_gams_derives_from_the_paths(data: MANAGEData, gams: Path) -> None:
    theirs, old = load_bau(gams), load("gha_gtap9_years")
    pairs = [
        (data.params[n], theirs.params[n], old.params[n])
        for n in (
            "p_GDP", "p_GDPProj", "p_GDPpc", "p_GDPpcProj", "p_ggdppcT",
            "p_popAge0", "p_popT",
        )
    ]  # fmt: skip
    pairs += [
        (data.fixed[n], theirs.fixed[n], old.fixed[n])
        for n in ("rgdpmp", "brateU", "drate")
    ]
    for ours, gams_cells, before in pairs:
        assert ours == pytest.approx(gams_cells, rel=1e-10)
        assert before != pytest.approx(gams_cells, rel=1e-4)


def test_the_baseline_matches_gams(baseline: Any, gams: Path) -> None:
    assert not _off(baseline.model, gams)


def test_a_policy_on_it_matches_gams(data: MANAGEData, baseline: Any) -> None:
    policy = policy_exercise(
        SHOCKS["vat_up"], 2016, LAST, MANAGE(dataset=data), baseline=baseline
    )
    policy.run()
    policy.require_solved()
    run = reference(
        "gha_gtap9_projections", "gams", task="simulation", shock="vat_up_2016", **KEY
    )
    assert not _off(policy.model, run / "GHA_vat_up_2016.gdx")


def test_a_target_is_below_the_emissions_of_its_baseline(
    data: MANAGEData, baseline: Any
) -> None:
    exercise = target_exercise(0.10, LAST, MANAGE(dataset=data), baseline=baseline)
    path = exercise.template.data().ghg_path
    # upstream counts the base year as the first (MANAGEData.ghg_target)
    for n, year in enumerate(baseline.model.periods[1:], start=2):
        emitted = baseline.model.value("emiGHG", ("GHGs",), year)
        assert path[year] == pytest.approx(emitted * (1 - 0.10 * n / 15), rel=1e-12)


def test_the_loaded_data_do_not_change() -> None:
    old = load("gha_gtap9_years")
    before = dict(old.params["p_GDP"])
    new = project(old, gdp_growth={2016: 9.0})
    assert old.params["p_GDP"] == before and old.productivity
    assert new.params["p_popT"] == old.params["p_popT"]
    assert new.productivity == {} and new.ghgs == {}


def test_a_second_call_adds_to_the_first() -> None:
    old = load("gha_gtap9_years")
    once = project(old, gdp_growth={2016: 5}, population_growth={2017: 1})
    twice = project(project(old, gdp_growth={2016: 5}), population_growth={2017: 1})
    assert once.params == twice.params and once.fixed == twice.fixed


@pytest.mark.parametrize(
    ("given", "says"),
    [
        ({}, "give gdp_growth"),
        ({"gdp_growth": {2014: 3}}, "2014 is not a year these data solve"),
        ({"gdp_growth": {2031: 3}}, "2015 to 2030"),
        ({"gdp_growth": {2016: float("nan")}}, "growth in percent"),
        ({"gdp_growth": {2016: -100}}, "growth in percent"),
        ({"population_growth": {2016: {"P0014": 1}}}, "PLT15"),
    ],
)
def test_wrong_paths(given: dict[str, Any], says: str) -> None:
    with pytest.raises(ValueError, match=says):
        project(load("gha_gtap9_years"), **given)


def test_a_policy_needs_the_baseline_of_its_data(
    data: MANAGEData, baseline: Any
) -> None:
    vat, ours = SHOCKS["vat_up"], MANAGE(dataset=data)
    with pytest.raises(ValueError, match="no baseline yet"):
        policy_exercise(vat, 2016, 2016, ours)
    with pytest.raises(ValueError, match="other data"):
        policy_exercise(
            vat, 2016, 2016, MANAGE(dataset=load("gha_gtap9_years")), baseline=baseline
        )
    with pytest.raises(ValueError, match=f"it goes to {LAST}"):
        policy_exercise(vat, 2016, LAST + 1, ours, baseline=baseline)


RATES: dict[str, Any] = {
    "rate_6": 6.0,
    "rate_path": {2016: 5.0, 2018: {"a-ely": 8.0}, 2020: 6.0},
}


def _depreciation(name: str) -> tuple[MANAGEData, Path]:
    run = reference(
        "gha_gtap9_depreciation", "gams", depreciation=name, task="baseline"
    )
    own = project(load("gha_gtap9_years"), depreciation=RATES[name])
    return own, run / "GHA_BaU.gdx"


@pytest.mark.parametrize("name", RATES)
def test_what_gams_derives_from_the_depreciation(name: str) -> None:
    data, gdx = _depreciation(name)
    theirs = load_bau(gdx)
    assert data.fixed["deprA"] == pytest.approx(theirs.fixed["deprA"], rel=1e-10)
    for var in ("depr", "kstock", "kstocke", "ror", "rorc", "rore", "grK", "deprA"):
        assert data.base[var] == pytest.approx(theirs.base[var], rel=1e-10), var
    # only a rate from the start changes the capital of 2014
    old = load("gha_gtap9_years").base["kstock"][()]
    assert data.base["kstock"][()] / old == pytest.approx(
        4 / 6 if name == "rate_6" else 1.0
    )


def test_a_depreciation_by_year_matches_gams() -> None:
    """``rate_6`` is solved in ``tests/family``: IPOPT does not reach its 2015."""
    data, gdx = _depreciation("rate_path")
    exercise = Exercise(MANAGE(dataset=data), manage_years(LAST))
    exercise.run()
    exercise.require_solved()
    assert not _off(exercise.model, gdx)


@pytest.mark.parametrize(
    ("rate", "says"),
    [
        (0, "percent a year"),
        ({2016: 100}, "percent a year"),
        ({2014: 5}, "2014 is not a year"),
        ({2016: {"a-xxx": 5}}, "no activity a-xxx"),
    ],
)
def test_wrong_depreciation(rate: Any, says: str) -> None:
    with pytest.raises(ValueError, match=says):
        project(load("gha_gtap9_years"), depreciation=rate)


def test_a_shock_to_a_rate_with_its_own_path_is_refused() -> None:
    """The rate takes its level of each year: the shock would last one year only."""
    worse = Shock("worse", (Change("deprA", lambda _: (("a-ely",),), scale=1.1),))
    data, _ = _depreciation("rate_path")
    assert data.projection is not None and data.path is not None
    found = Projection(
        depreciation=data.projection.depreciation,
        productivity=(("2015", 0.0), ("2016", 0.0)),
    )
    template = MANAGE(bau_path=data.path, projection=found)
    with pytest.raises(ValueError, match="deprA takes the baseline's level"):
        policy_exercise(worse, 2016, 2016, template)
