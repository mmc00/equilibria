"""MANAGE on the family (JAX) backend against GAMS, with no Pyomo model.

The same runs the Pyomo route is checked on: the one-year shocks, each against
its own GAMS run, and a policy over several years with real GDP free.
``MANAGE_LAST_YEAR=2030`` runs the policy to the last recorded year.
"""

from __future__ import annotations

import itertools
import os
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

pytest.importorskip("jax")

from equilibria.compare.mapping import Mapping  # noqa: E402
from equilibria.compare.report import compare  # noqa: E402
from equilibria.manage import (  # noqa: E402
    Exercise,
    build_country,
    check_steps,
    load,
    manage_years,
    project,
)
from equilibria.sources import DATA_ROOT, reference  # noqa: E402
from equilibria.templates.manage.continuation import Continuation  # noqa: E402
from equilibria.templates.manage.data import save_built  # noqa: E402
from equilibria.templates.manage.parity import (  # noqa: E402
    compare_map,
    families,
    gdx_solution,
    model_solution,
)
from equilibria.templates.manage.shocks import (  # noqa: E402
    SHOCKS,
    manage_policy_years,
    policy_exercise,
    shock_exercise,
    sign_flips,
    target_exercise,
)
from equilibria.templates.manage.template import MANAGE  # noqa: E402
from tests.family.test_family_e2e import _spies  # noqa: E402
from tests.templates.manage.test_build_country import (  # noqa: E402
    COL_VINTAGES,
    from_sam_of,
)
from tests.templates.manage.test_manage_ghg_target import (  # noqa: E402
    LOOSE_IN_GAMS,
    off_gams,
)

LAST = os.environ.get("MANAGE_LAST_YEAR")


def _bau(dataset: str, year: int) -> Path:
    run = reference(
        dataset, "gams", form="mcp", task="baseline", year=year,
        mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / "GHA_BaU.gdx"


def _off(model: Any, gdx: Path, years: list[str]) -> set[tuple]:
    """The cells of ``years`` out of the map's tolerance (``dummy``, GAMS's
    objective, has one record for a whole run of several years)."""
    b = gdx_solution(gdx, [n for n in families(model) if n != "dummy"])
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
    report = compare(model_solution(model, gdx, years=years), b, mapping, reference="b")
    o = report.overall
    assert report.periods_compared == years
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    return {
        (var, *s["max_cell"], s["max"])
        for var, s in report.summary.items()
        if s["passed"] != s["cells"]
    }


def test_same_closure_as_pyomo() -> None:
    """The cells no row reads are the ones the Pyomo route finds, and the year is
    square with the 9,452 columns of GAMS's model."""
    gdx = _bau("gha_gtap9", 2015)
    model: Any = MANAGE(bau_path=gdx, backend="family").build(("2014", "2015"))
    pyomo: Any = MANAGE(bau_path=gdx).build(("2014", "2015"))
    assert model.manage_unread == pyomo.manage_unread
    assert model.exogenous() == pyomo.exogenous()
    free = sum(
        int((~v.fixed[v.period == "2015"]).sum()) for v in model.mp.vars.values()
    )
    rows = sum(int((r.period == "2015").sum()) for r in model.mp.rows.values())
    assert free == rows == 9452


@pytest.mark.parametrize("shock", SHOCKS)
def test_shock_matches_gams(shock: str) -> None:
    base = MANAGE(bau_path=_bau("gha_gtap9", 2015), backend="family")
    exercise = shock_exercise(shock, base)
    codes = exercise.run()
    assert codes["2015"]["code"] == "optimal", codes
    gdx = reference("gha_gtap9_shocks", "gams", shock=shock) / "GHA_BaU.gdx"
    assert not _off(exercise.model, gdx, ["2014", "2015"])
    assert sign_flips(exercise.model, "2014", "2015") == []


def _policy(shock: str, last: int, strategy: Any = None) -> tuple[Any, dict, set]:
    """The run of ``shock`` from 2016 to ``last``: model, codes, cells off GAMS's."""
    base = MANAGE(bau_path=_bau("gha_gtap9_years", 2030), backend="family")
    exercise = policy_exercise(SHOCKS[shock], 2016, last, base)
    if strategy is not None:
        exercise.recipe = manage_policy_years(2016, last, strategy=strategy)
    codes: dict[str, Any] = exercise.run()
    gdx = reference(
        "gha_gtap9_policy_years", "gams", form="mcp", task="simulation",
        shock=f"{shock}_2016", year=2030, mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    years = [str(y) for y in range(2014, last + 1)]
    off = _off(exercise.model, gdx / f"GHA_{shock}_2016.gdx", years)
    return exercise.model, codes, off


def test_policy_over_years_matches_gams_with_no_pyomo_model() -> None:
    last = int(LAST or 2018)
    with _spies() as calls:
        _, codes, off = _policy("agri_labour", last)
    assert calls == {"ConcreteModel": 0, "PyomoNLP": 0, "identify_variables": 0}
    assert {codes[str(y)]["code"] for y in range(2015, last + 1)} == {"optimal"}, codes
    assert not off


def test_a_jump_to_a_false_solution_is_taken_back() -> None:
    """The higher VAT ends the government's borrowing in 2016. In one step the solver
    ends at a point with negative use of capital, which also solves the rows: the
    strategy halves the step until no sign changes, and reaches GAMS's."""
    solves: list[str] = []
    strategy = Continuation(year_steps=1, shock_steps=1)

    def counted(model: Any, solver: Any) -> str:
        def one(m: Any) -> str:
            solves.append(solver(m))
            return solves[-1]

        return strategy(model, one)

    _, codes, off = _policy("vat_up", int(LAST or 2016), counted)
    assert codes["2016"]["code"] == "optimal", codes
    assert not off
    # 2015, 2016 and the shock are three solves: the rest are steps taken again
    assert len(solves) > 3


def _target(last: int) -> Any:
    base = MANAGE(bau_path=_bau("gha_gtap9_years", 2030), backend="family")
    exercise = target_exercise(0.10, last, base)
    codes: dict[str, Any] = exercise.run()
    assert {codes[str(y)]["code"] for y in range(2015, last + 1)} == {"optimal"}, codes
    return exercise


def test_an_emission_target_matches_gams() -> None:
    last = int(LAST or 2016)
    gdx = reference(
        "gha_gtap9_policy_years", "gams", form="mcp", task="simulation",
        shock="ghg_target_10", year=2030, mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    model = _target(last).model
    years = [str(y) for y in range(2014, last + 1)]
    assert off_gams(model, gdx / "GHA_ghg_target_10.gdx", years) <= LOOSE_IN_GAMS


def test_a_target_does_not_depend_on_the_steps() -> None:
    assert check_steps(_target(2015)).empty


def test_another_depreciation_and_a_policy_on_it() -> None:
    """6 % from the base year on, and the VAT on that baseline, match GAMS. The policy
    starts from the baseline's solution: from last year's levels the solver goes to a
    second one in 2015, before any shock, with electronics shut down."""
    last = int(LAST or 2016)
    data = project(load("gha_gtap9_years"), depreciation=6.0)
    base = MANAGE(dataset=data, backend="family")
    baseline: Any = Exercise(base, manage_years(last))
    baseline.run()
    baseline.require_solved()
    gdx = reference(
        "gha_gtap9_depreciation", "gams", depreciation="rate_6", task="baseline"
    )
    years = [str(y) for y in range(2014, last + 1)]
    assert not _off(baseline.model, gdx / "GHA_BaU.gdx", years)

    policy: Any = policy_exercise(SHOCKS["vat_up"], 2016, last, base, baseline=baseline)
    policy.run()
    policy.require_solved()
    for name, key in (("rgdpmp", ()), ("xs", ("c-ele",)), ("interest", ())):
        assert policy.model.value(name, key, "2015") == pytest.approx(
            baseline.model.value(name, key, "2015"), rel=1e-8
        )
    assert policy.model.value("rgdpmp", (), "2016") < 0.99 * baseline.model.value(
        "rgdpmp", (), "2016"
    )
    assert sign_flips(policy.model, "2015", "2016") == []
    run = reference(
        "gha_gtap9_depreciation", "gams", depreciation="rate_6", task="simulation"
    )
    assert not _off(policy.model, run / "GHA_vat_up_2016.gdx", years)


def test_costa_rica_matches_gams() -> None:
    """Another country, with the same code. With the VAT 2 points higher the government
    stops borrowing until 2020, when GDP falls 4 %: that year is reached from the
    baseline's, since last year's solution is across the kink of ``e_interest``."""
    last = int(LAST or 2020)
    years = [str(y) for y in range(2014, last + 1)]
    base = MANAGE(dataset=load("cri_gtap9"), backend="family")
    baseline: Any = Exercise(base, manage_years(last))
    baseline.run()
    baseline.require_solved()
    assert not _off(
        baseline.model,
        reference("cri_gtap9", "gams", task="baseline") / "CRI_BaU.gdx",
        years,
    )

    policy: Any = policy_exercise(SHOCKS["vat_up"], 2016, last, base, baseline=baseline)
    policy.run()
    policy.require_solved()
    gdx = reference("cri_gtap9", "gams", task="simulation") / "CRI_vat_up_2016.gdx"
    # GAMS needs four attempts in 2020 and restarts from other levels, which stay in the
    # transfers of the rest of the world: no row reads them
    assert {c[:3] for c in _off(policy.model, gdx, years)} == {
        ("totTr", "2020", ("w-ww_world",))
    }
    interest = {y: policy.model.value("interest", (), y) for y in ("2019", "2020")}
    assert interest["2019"] < 0.2 < 4 < interest["2020"]


def test_old_and_new_capital_and_a_policy_match_gams() -> None:
    """With GAMS's ``vintages on``, the VAT 2 points higher from 2016 on. The baseline to
    the same year is in ``tests/templates/manage/test_manage_vintages.py``, on Pyomo."""
    last = int(LAST or 2016)
    years = [str(y) for y in range(2014, last + 1)]
    base = MANAGE(dataset=load("gha_gtap9_vintages"), backend="family")
    policy: Any = policy_exercise(SHOCKS["vat_up"], 2016, last, base)
    policy.run()
    policy.require_solved()
    for prior, year in itertools.pairwise(years):
        assert sign_flips(policy.model, prior, year) == []
    gdx = reference("gha_gtap9_vintages", "gams", task="simulation", year=2030)
    off = off_gams(policy.model, gdx / "GHA_vat_up_2016.gdx", years)
    # the government hardly borrows in 2016 (FundG is 1e-6): GAMS's row of the rate is
    # loose, and the average interest on the foreign debt reads that rate, which weighs
    # over 1e-6 once the debt of 2014 has left the average
    loose = {("interest", "2016")} | {
        (name, year)
        for name in ("avgDebtInt", "debtInterest")
        for year in ("2029", "2030")
    }
    assert {c[:2] for c in off} <= loose, off


def test_a_country_built_in_python_matches_gams(tmp_path, monkeypatch) -> None:
    """Colombia, never used to write ``build_country``: GTAP's data to 2016 with no GAMS,
    against the program of the World Bank. What is left is the balancing of the SAM."""
    monkeypatch.setenv("EQUILIBRIA_MANAGE_CACHE", str(tmp_path))
    gdx = DATA_ROOT / "manage/gtap9_build/COL_BaU.gdx"
    years = ["2014", "2015", "2016"]
    models = []
    for data in (load(gdx), build_country("COL", 2016)):
        run: Any = Exercise(MANAGE(dataset=data, backend="family"), manage_years(2016))
        run.run()
        run.require_solved()
        models.append(run.model)
    from_gams, ours = models
    # the change of a use of land that hardly changes: a difference of two close areas
    ((*cell, gap),) = _off(from_gams, gdx, years)
    assert cell == ["dCarbon", "2015", ("f-AEZ12", "Otherland")] and gap < 1e-5
    for name in ("gdpmp", "cpi", "savf", "debtGDP", "totExp", "totimp"):
        for year in years:
            theirs = from_gams.value(name, (), year)
            assert ours.value(name, (), year) == pytest.approx(theirs, rel=1e-4), name


def test_a_country_built_with_two_capitals_matches_gams(tmp_path) -> None:
    """Colombia with old and new capital, calibrated in Python from the SAM of GAMS and
    solved, against GAMS. The emissions are not compared: GAMS takes the gases in tonnes of
    the gas. 2016, and 2019 with ``MANAGE_LAST_YEAR`` set."""
    last = 2019 if LAST else 2016
    built = save_built(from_sam_of(COL_VINTAGES, "COL", 2019), tmp_path / "COL.json.gz")
    assert built.path is not None
    template = MANAGE(dataset=load(built.path), backend="family")
    run: Any = Exercise(template, manage_years(last))
    run.run()
    run.require_solved()
    years = [str(y) for y in range(2014, last + 1)]
    gaps = _off(run.model, COL_VINTAGES, years)
    # the level of a CDE demand is free, and the carbon of the land is an emission
    other = ("emi", "chiEmi", "dCarbon", "cdeInt", "consScale", "uh")
    far = [g for g in gaps if not g[0].startswith(other) and g[-1] > 1e-4]
    assert far == []
