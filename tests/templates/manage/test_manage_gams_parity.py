"""MANAGE's 2015 solve against GAMS, cell by cell, at the maintainer's tolerance.

``Exercise(ManageTemplate()).run()`` solves the 8,843-row 2015 system with
IPOPT (12 iterations, under a second in IPOPT; the build is about 10 s).

- ``test_matches_gams[2014|2015]``: every cell of every family against
  GHA_BaU.gdx (nlpec-ipopt), through ``compare/maps/manage.yaml``
  (``tol: rel 1e-6, abs_floor 1e-8`` on every row, set by the maintainer);
  no cell missing on either side but the map's exclusions (families with no
  2014 record in the GDX, which must be 0 in A).
- ``test_matches_path``: the 8,843 core columns against PATH's solution
  (``out.gdx``: ``x1..xN``, named by ``gha2015_dict.txt``), in solve units.

One cell fails both, ``walras(2015)``: Walras's slack, numerically zero on
every side (Python 2.3e-11, nlpec-ipopt -3.1e-10, PATH 2.0e-7), which the
abs_floor of 1e-8 turns into a relative gap of 0.03 and 1.0. The two cases
are ``xfail(strict=True)`` until the maintainer decides;
``test_only_walras_is_off`` fails if any other cell does.
"""

from __future__ import annotations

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
from equilibria.templates.manage.template import REPORTING_COLUMNS, ManageTemplate

YEAR = "2015"
WALRAS = ("walras", YEAR, ())
OPEN = "walras(2015) is Walras's slack, ~0 on every side; the maintainer decides"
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


@pytest.mark.parametrize(
    "year",
    ["2014", pytest.param(YEAR, marks=pytest.mark.xfail(strict=True, reason=OPEN))],
)
def test_matches_gams(run, template, year: str) -> None:  # noqa: ANN001
    report = _gams_report(run, template, year)
    assert report.periods_compared == [year]
    _check(report)


def test_excluded_cells_are_zero(run) -> None:  # noqa: ANN001
    """The map's exclusions are the families GHA_BaU.gdx has no 2014 record
    of: A must be 0 there, as GAMS's default level."""
    exercise, _ = run
    model = exercise.model
    excluded = {e["var"] for e in yaml.safe_load(MAP.read_text())["exclude"]}
    off = {
        (name, key): v
        for name in excluded
        for key, v in model.values(name, "2014").items()
        if v != 0
    }
    assert off == {}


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
        if fam in REPORTING_COLUMNS:
            continue
        rec = read_variable_values(gdx, f"x{j}")
        levels.setdefault(fam, {})[tuple(idx)] = (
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
    return compare(a, b, Mapping.from_dict(raw), reference="b")


@pytest.fixture(scope="module")
def path_report(run, template, dict_path: Path):  # noqa: ANN001, ANN201
    return _path_report(run, template, dict_path)


@pytest.mark.xfail(strict=True, reason=OPEN)
def test_matches_path(path_report) -> None:  # noqa: ANN001
    assert path_report.overall["cells"] == 8843
    _check(path_report)


def test_only_walras_is_off(run, template, path_report) -> None:  # noqa: ANN001
    """The xfails above hide nothing else: against each reference the only
    cell off the tolerance is walras(2015), no cell is missing, and the
    solved columns are all 8,843."""
    gams = _gams_report(run, template, YEAR)
    for report in (gams, path_report):
        o = report.overall
        assert o["missing_in_a"] == o["missing_in_b"] == 0, o
        assert o["cells"] - o["passed"] == 1, o
        assert _failed(report) == {WALRAS}
    assert path_report.overall["cells"] == 8843
