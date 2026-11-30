"""MANAGE's 2015 solve against GAMS, cell by cell, at the maintainer's tolerance.

``Exercise(ManageTemplate()).run()`` solves the 9,452-row 2015 system (the core
and the reporting rows of groups L and M) with IPOPT.

- ``test_matches_gams[2014|2015]``: every cell of every family against
  GHA_BaU.gdx (nlpec-ipopt), through ``compare/maps/manage.yaml``
  (``tol: rel 1e-6, abs_floor 1e-8`` on every row, set by the maintainer);
  no cell missing on either side but the map's exclusions (families with no
  record in the GDX in that year, which must be 0 in A).
- ``test_matches_path``: the 9,452 columns against PATH's solution
  (``out.gdx``: ``x1..xN``, named by ``gha2015_dict.txt``), in solve units.

``walras`` (Walras's slack, numerically zero on every side: Python 2.3e-11,
nlpec-ipopt -3.1e-10, PATH 2.0e-7) is compared at a fixed margin of 1e-6
(abs_floor 1.0, the maintainer's decision); ``test_walras_margin`` checks the
map keeps it so, and that it is the only row that is not rel 1e-6 / 1e-8.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import yaml

from equilibria.compare.mapping import Mapping
from equilibria.compare.report import compare
from equilibria.compare.sources import from_dict
from equilibria.core.exercise import Exercise
from equilibria.sources import reference
from equilibria.templates.manage.convert import read_dict
from equilibria.templates.manage.parity import families, gdx_solution, model_solution
from equilibria.templates.manage.template import ManageTemplate

YEAR = "2015"
MAP = Path(__file__).parents[3] / "src/equilibria/compare/maps/manage.yaml"


@pytest.fixture(scope="module")
def template(bau_path: Path) -> ManageTemplate:
    return ManageTemplate(bau_path=bau_path)


@pytest.fixture(scope="module")
def run(template):  # noqa: ANN001, ANN201
    exercise = Exercise(template)
    codes = exercise.run()
    return exercise, codes


def _vector(model) -> dict[tuple[str, tuple], float]:  # noqa: ANN001
    return {
        (name, key): model.value(name, key, YEAR)
        for name in model.var_names()
        for key in model.var_cells(name, YEAR)
    }


def test_solve_converges(run) -> None:  # noqa: ANN001
    exercise, codes = run
    assert codes[YEAR]["code"] == "optimal", codes
    model = exercise.model
    walras = model.value("walras", (), YEAR)
    assert abs(walras) < 1e-8 * model.value("gdpmp", (), YEAR)


def test_second_run_identical(run, template) -> None:  # noqa: ANN001
    """A second run gives the same 2015 vector, bit for bit."""
    first, _ = run
    second = Exercise(template)
    second.run()
    assert _vector(first.model) == _vector(second.model)


def _gams_report(run, template, year: str) -> Any:  # noqa: ANN001
    exercise, _ = run
    model = exercise.model
    a = model_solution(model, template.bau_path, years=(year,))
    b = gdx_solution(template.bau_path, families(model))
    return compare(a, b, Mapping.builtin("manage"), reference="b")


def _failed(report: Any) -> set[tuple]:
    """``(variable, period, index)`` of every cell off the tolerance."""
    out: set[tuple] = set()
    for var, s in report.summary.items():
        if s["passed"] != s["cells"]:
            out.add((var, *s["max_cell"]))
    return out


def _check(report: Any) -> None:
    o = report.overall
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    assert o["passed"] == o["cells"], (o, sorted(_failed(report)))


@pytest.mark.parametrize("year", ["2014", YEAR])
def test_matches_gams(run, template, year: str) -> None:  # noqa: ANN001
    report = _gams_report(run, template, year)
    assert report.periods_compared == [year]
    _check(report)


def test_excluded_cells_are_zero(run, bau_path: Path) -> None:  # noqa: ANN001
    """The map's exclusions are the families GHA_BaU.gdx has no record of in
    a year: A must be 0 there, as GAMS's default level, and the GDX must hold
    no record of the family that year."""
    from equilibria.templates.manage.data import gams_levels

    exercise, _ = run
    model = exercise.model
    excluded = {
        (e["var"], year)
        for e in yaml.safe_load(MAP.read_text())["exclude"]
        for year in e["where"]["period"]
    }
    off = {
        (name, year, key): v
        for name, year in excluded
        for key, v in model.values(name, year).items()
        if v != 0
    }
    assert off == {}
    for year in ("2014", YEAR):
        held = {k.lower() for k, v in gams_levels(bau_path, year).items() if v}
        assert {n for n, y in excluded if y == year and n.lower() in held} == set()


def _path_report(run, template, dict_path: Path) -> Any:  # noqa: ANN001
    from equilibria.babel.gdx.reader import read_gdx, read_variable_values

    exercise, _ = run
    model = exercise.model
    folder = reference(
        "gha_gtap9", "gams", form="mcp", task="baseline", year=2015,
        mcp_solver="path",
    )  # fmt: skip
    gdx = read_gdx(folder / "out.gdx")
    levels: dict[str, dict[tuple, float]] = {}
    for j, (fam, idx) in enumerate(read_dict(dict_path).cols, start=1):
        rec = read_variable_values(gdx, f"x{j}")
        # a column with no year (dummy, model.inc:686) is of the solve year
        key = tuple(idx) if idx and idx[-1] == YEAR else (*idx, YEAR)
        levels.setdefault(fam, {})[key] = (
            next(iter(rec.values()))["level"] if rec else 0.0
        )
    b = from_dict(levels, period_dim=-1, origin="PATH out.gdx")
    a = model_solution(
        model,
        template.bau_path,
        years=(YEAR,),
        cells=template.free_read(model, YEAR),
        scaled=False,
    )
    # the same rows, in solve units on both sides (CONVERT is not rescaled)
    raw = yaml.safe_load(MAP.read_text())
    raw["variables"] = [
        {
            **v,
            "a": {k: x for k, x in v["a"].items() if k != "divide_by"},
            "b": {k: x for k, x in v["b"].items() if k != "divide_by"},
        }
        for v in raw["variables"]
        if v["name"] in levels
    ]
    raw.pop("exclude", None)
    return _PathRun(a, b, raw, compare(a, b, Mapping.from_dict(raw), reference="b"))


@dataclass(frozen=True)
class _PathRun:
    """PATH's side of the comparison: A, B, the map as a dict, the report."""

    a: Any
    b: Any
    mapping_raw: dict
    report: Any


@pytest.fixture(scope="module")
def path_report(run, template, dict_path: Path):  # noqa: ANN001, ANN201
    return _path_report(run, template, dict_path)


def test_matches_path(path_report) -> None:  # noqa: ANN001
    assert path_report.report.overall["cells"] == 9452
    _check(path_report.report)


def test_walras_margin() -> None:
    """Every row is rel 1e-6 / abs_floor 1e-8 but walras's, which is the fixed
    margin |A-B| <= 1e-6 (abs_floor 1.0) with its reason."""
    rows = yaml.safe_load(MAP.read_text())["variables"]
    other = {
        v["name"] for v in rows if v["tol"] != {"rel": 1.0e-6, "abs_floor": 1.0e-8}
    }
    assert other == {"walras"}
    (walras,) = (v for v in rows if v["name"] == "walras")
    assert walras["tol"] == {"rel": 1.0e-6, "abs_floor": 1.0}
    assert "slack" in walras["why"]


def _general(raw: dict) -> Mapping:
    """``raw`` with walras's row at the general rel 1e-6 / abs_floor 1e-8."""
    rows = [
        {**v, "tol": {"rel": 1.0e-6, "abs_floor": 1.0e-8}}
        if v["name"] == "walras"
        else v
        for v in raw["variables"]
    ]
    return Mapping.from_dict({**raw, "variables": rows})


def test_only_walras_is_off(run, template, path_report) -> None:  # noqa: ANN001
    """The margin covers one cell and nothing else: at the general tolerance,
    against each reference, the only cell off is walras(2015), none missing."""
    exercise, _ = run
    model = exercise.model
    raw = yaml.safe_load(MAP.read_text())
    gams = compare(
        model_solution(model, template.bau_path, years=(YEAR,)),
        gdx_solution(template.bau_path, families(model)),
        _general(raw),
        reference="b",
    )
    path_raw = path_report.mapping_raw
    path = compare(path_report.a, path_report.b, _general(path_raw), reference="b")
    for report in (gams, path):
        o = report.overall
        assert o["missing_in_a"] == o["missing_in_b"] == 0, o
        assert o["cells"] - o["passed"] == 1, o
        assert _failed(report) == {("walras", YEAR, ())}


# the emission and land families rescale.inc (and run.gms:402) converted:
# without their conversion each is off by its factor
RESCALED_REPORTING = (
    "emiComm", "emiFact", "emiXP", "emiSecA", "emiTot", "emiGHG", "emiInv",
    "emiInt", "dCarbon", "lCovArea", "gdpfc", "rgdpfc", "SectTot",
)  # fmt: skip
# ... and the ones whose factor is not reEscale alone (emiInt:
# reEscale/reScale; lCovArea: 1/(inScale·usd)): read at reEscale, they fail
NOT_RE_ESCALE = ("emiInt", "lCovArea")


@pytest.fixture(scope="module")
def solutions(run, template):  # noqa: ANN001, ANN201
    """A and B of the solve year, read once for the mutants."""
    exercise, _ = run
    model = exercise.model
    a = model_solution(model, template.bau_path, years=(YEAR,))
    return a, gdx_solution(template.bau_path, families(model))


def _mutant_report(solutions, name: str, b_divide: list) -> dict:  # noqa: ANN001
    """The map's row of ``name`` alone, without its conversion on A and with
    ``b_divide`` (or none) on B, against the solve year."""
    raw = yaml.safe_load(MAP.read_text())
    (v,) = (v for v in raw["variables"] if v["name"] == name)
    a = {k: x for k, x in v["a"].items() if k != "divide_by"}
    b = {k: x for k, x in v["b"].items() if k != "divide_by"}
    if b_divide:
        b["divide_by"] = b_divide
    mapping = Mapping.from_dict(
        {"variables": [{**v, "a": a, "b": b}], "thresholds": raw["thresholds"]}
    )
    a_side, b_side = solutions
    report = compare(a_side, b_side, mapping, reference="b")
    return report.summary[name]


@pytest.mark.parametrize("name", RESCALED_REPORTING)
def test_mutant_without_the_rescale(solutions, name: str) -> None:  # noqa: ANN001
    s = _mutant_report(solutions, name, [])
    assert s["passed"] < s["cells"], s


# rescale.inc converts these on part of their domain only (rescale.py:
# emiComm on emiCommFlag, emiFact on actFp x aact, emiXP on aact)
PARTIAL_DOMAIN = ("emiComm", "emiFact", "emiXP")


@pytest.mark.parametrize("name", PARTIAL_DOMAIN)
def test_unscaled_corner_is_zero(template, name: str) -> None:  # noqa: ANN001
    """In GHA every GDX record of these families lies inside the rescaled
    domain: the corner outside it is all 0, so the per-cell tables are not yet
    tested there. A dataset with a record outside fails here, loudly."""
    from equilibria.templates.manage.data import gams_levels, open_gdx
    from equilibria.templates.manage.rescale import RESCALED

    gdx = open_gdx(template.bau_path)
    rule = RESCALED[name.lower()]
    for year in ("2014", YEAR):
        cells = {k.lower(): v for k, v in gams_levels(template.bau_path, year).items()}
        corner = {
            k: v
            for k, v in cells[name.lower()].items()
            if not rule.applies(k, gdx.member)
        }
        assert all(v == 0 for v in corner.values()), (year, corner)


@pytest.mark.parametrize("name", NOT_RE_ESCALE)
def test_mutant_rescale_at_re_escale(solutions, name: str) -> None:  # noqa: ANN001
    s = _mutant_report(solutions, name, [{"param": "reEscale", "dims": []}])
    assert s["passed"] < s["cells"], s
