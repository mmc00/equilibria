"""An emission target over several years: total greenhouse gases on a path below the
baseline's and one tax that reaches it (upstream's ``redGhg.inc``).

The run here stops in 2016; ``MANAGE_LAST_YEAR=2030`` runs every recorded year.
"""

from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from equilibria.compare.report import compare
from equilibria.sources import reference
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import load_bau
from equilibria.templates.manage.parity import (
    compare_map,
    families,
    gdx_solution,
    model_solution,
)
from equilibria.templates.manage.shocks import sign_flips, target_exercise
from equilibria.templates.manage.template import MANAGE

LAST = int(os.environ.get("MANAGE_LAST_YEAR") or 2016)
CUT = 0.10
# GAMS's baseline has 9,452 rows; the tax adds 151 rates, 151 real rates and the
# revenue of 125 agents and 61 activities
ROWS = 9452 + 151 + 151 + 125 + 61
# interest(2017): loose in GAMS's own row (test_manage_years.LOOSE_IN_GAMS)
LOOSE_IN_GAMS = {("interest", "2017", ())}


@pytest.fixture(scope="module")
def bau() -> Path:
    run = reference(
        "gha_gtap9_years", "gams", form="mcp", task="baseline", year=2030,
        mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / "GHA_BaU.gdx"


@pytest.fixture(scope="module")
def gdx() -> Path:
    run = reference(
        "gha_gtap9_policy_years", "gams", form="mcp", task="simulation",
        shock="ghg_target_10", year=2030, mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / "GHA_ghg_target_10.gdx"


def off_gams(model: Any, gdx: Path, years: list[str]) -> set[tuple]:
    """The cells of ``years`` out of the map's tolerance, none missing."""
    names = [n for n in families(model) if n != "dummy"]
    b = gdx_solution(gdx, names)
    b = replace(
        b,
        levels={
            n: {k: v for k, v in cells.items() if k[0] in years}
            for n, cells in b.levels.items()
        },
    )
    full = compare_map(model)
    mapping = replace(
        full,
        variables=tuple(v for v in full.variables if v.name != "dummy"),
        cell_exclusions=tuple(e for e in full.cell_exclusions if e.variable != "dummy"),
    )
    assert {v.name for v in mapping.variables} == set(names)
    report = compare(model_solution(model, gdx, years=years), b, mapping, reference="b")
    o = report.overall
    assert report.periods_compared == years
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    return {(c.variable, c.period, c.index) for c in report.cells if not c.passed}


@pytest.fixture(scope="module")
def run(bau: Path) -> Any:
    exercise = target_exercise(CUT, LAST, MANAGE(bau_path=bau))
    codes: dict[str, Any] = exercise.run()
    assert {codes[str(y)]["code"] for y in range(2015, LAST + 1)} == {"optimal"}
    return exercise


def test_target_matches_gams(run: Any, gdx: Path) -> None:
    years = [str(y) for y in range(2014, LAST + 1)]
    assert off_gams(run.model, gdx, years) <= LOOSE_IN_GAMS
    for prior, year in zip(years, years[1:], strict=False):
        assert sign_flips(run.model, prior, year) == []


def test_the_tax_pays_for_the_cut(run: Any, bau: Path) -> None:
    """Emissions are the path's, the tax grows, and its revenue is the tax on every
    tonne: the government collects what the agents pay."""
    m, base = run.model, load_bau(bau)
    tax = [m.value("tEmiD0", (), str(y)) for y in range(2015, LAST + 1)]
    assert 0 < tax[0] < tax[1]
    for n, year in enumerate(("2015", "2016"), start=2):
        emitted = m.value("emiGHG", ("GHGs",), year)
        assert emitted == pytest.approx(base.ghgs[year] * (1 - CUT * n / 15), rel=1e-9)
        assert m.value("rgdpmp", (), year) < base.params["p_GDP"][(year,)]
        revenue = m.value("yg", ("Emi",), year) + m.value("yg", ("EmiXP",), year)
        assert revenue > 0
        assert revenue == pytest.approx(emitted * tax[n - 2], rel=1e-6)


def test_the_model_has_gams_rows(run: Any) -> None:
    """Square, with the 488 rows of the tax more than the baseline. GAMS counts 9,685:
    it drops the 255 rows of productivity, which this model keeps as identities."""
    template, m, year = run.template, run.model, str(LAST)
    rows = sum(len(m.active_rows(f"{f}_con", year)) for f in template.families())
    assert rows == len(template.free_read(m, year)) == ROWS == 9685 + 255


def test_the_closure_is_gams(bau: Path, gdx: Path) -> None:
    """The cells held are the ones GAMS holds in its run with the target, in every
    year, and emissions are held at its level."""
    ours, gams = load_bau(bau).simulation().ghg_target(CUT), load_bau(gdx)
    for year in ours.years[1:]:
        held = {(n, k) for n, c in ours.fixed_in(year).items() for k in c}
        assert held == {(n, k) for n, c in gams.fixed_in(year).items() for k in c}
        level = gams.fixed_in(year)["emiGHG"][("GHGs",)]
        assert ours.ghg_path[year] == pytest.approx(level, rel=1e-12)


def test_the_path_and_its_errors(bau: Path) -> None:
    data = load_bau(bau)
    path = data.ghg_target(CUT).ghg_path
    cut = {y: round(100 * (1 - path[y] / data.ghgs[y]), 2) for y in ("2015", "2030")}
    assert cut == {"2015": 1.33, "2030": 11.33}
    for bad in (0.0, 1.0, -0.1):
        with pytest.raises(ValueError, match="a share between 0 and 1"):
            data.ghg_target(bad)
    with pytest.raises(ValueError, match="emissions would reach 0"):
        data.ghg_target(0.95)
    one_year = replace(data, years=("2014", "2015"))
    with pytest.raises(ValueError, match="two solved years or more"):
        one_year.ghg_target(CUT)
    with pytest.raises(ValueError, match="needs the emission rows"):
        MANAGE(
            bau_path=bau,
            include_reporting=False,
            closure=MANAGEClosureConfig.ghg_target(CUT),
        )


def test_without_a_target_there_is_no_tax(bau: Path) -> None:
    template = MANAGE(bau_path=bau)
    names = set(template.create_model().variable_manager.list_vars())
    assert "tEmi" in names
    assert not {"tEmiD0", "rtEmi", "ygEmi", "ygEmiXP"} & names
