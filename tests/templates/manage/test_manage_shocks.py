"""MANAGE's shocks against GAMS, each against its own recorded run, every cell.

Each shock of ``shocks.SHOCKS`` is a shock file of
``data/manage/gha_gtap9_shocks`` that GAMS ran (task Baseline, 2014 calibrated,
2015 solved with the shock), recorded as
``reference("gha_gtap9_shocks", "gams", shock=<name>)``. Python runs the same
shock (``shocks.shock_exercise``: the template built with the shock's hold
cells, the recipe ``manage_shock_year``) and is compared with that run:

- ``test_matches_gams_shock[<name>-<year>]``: every cell of every family, both
  years, through ``compare/maps/manage.yaml`` at the approved tolerance (rel
  1e-6, abs_floor 1e-8; walras's fixed margin), no cell missing on either side
  but the map's exclusions (families with no 2014 record, 0 in A);
- ``test_shock_moves_the_model[<name>]``: the largest change of a free 2015
  cell from the baseline (GHA_BaU.gdx of the recorded baseline) to the shock,
  ``d = |shock - base| / max(|base|, abs_floor)`` with each family's floor of the
  map, is more than 100 × the tolerance in our run and in GAMS's (a provisional
  margin: the maintainer has not set one). A shock that never reached the model
  stays within the tolerance of the baseline, as the baseline parity shows;
- ``test_closure_is_the_shock_files[<name>]``: the cells GAMS fixes in the shock
  run and not in the baseline are the shock's ``hold`` cells, and none is
  released.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from tests.templates.manage.conftest import gams_run

from equilibria.compare.mapping import Mapping
from equilibria.compare.report import compare
from equilibria.sources import reference
from equilibria.templates.manage.calibration import gams_cell
from equilibria.templates.manage.data import gams_levels, load_bau
from equilibria.templates.manage.parity import families, gdx_solution, model_solution
from equilibria.templates.manage.shocks import SHOCKS, hold_cells, shock_exercise
from equilibria.templates.manage.template import ManageTemplate

YEAR = "2015"
NAMES = tuple(SHOCKS)
REL = 1.0e-6
# provisional (the maintainer has not set it): a shock must move some free
# cell by more than this many times the tolerance, in our run and in GAMS's
MOVES = 100


def shock_gdx(name: str) -> Path:
    return reference("gha_gtap9_shocks", "gams", shock=name) / "GHA_BaU.gdx"


def _base_gdx() -> Path:
    return gams_run() / "GHA_BaU.gdx"


@pytest.fixture(scope="module", params=NAMES)
def shocked(request):  # noqa: ANN001, ANN201
    """One shock's Python run: ``(name, exercise, codes)``."""
    name = request.param
    exercise = shock_exercise(name, ManageTemplate(bau_path=_base_gdx()))
    codes = exercise.run()
    return name, exercise, codes


def _failed(report: Any) -> list[tuple]:
    return sorted(
        (var, *s["max_cell"], s["max"], s["cells"] - s["passed"])
        for var, s in report.summary.items()
        if s["passed"] != s["cells"]
    )


def _report(shocked, year: str) -> Any:  # noqa: ANN001
    name, exercise, codes = shocked
    assert codes[YEAR]["code"] == "optimal", codes
    model = exercise.model
    gdx = shock_gdx(name)
    report = compare(
        model_solution(model, gdx, years=(year,)),
        gdx_solution(gdx, families(model)),
        Mapping.builtin("manage"),
        reference="b",
    )
    assert report.periods_compared == [year]
    o = report.overall
    assert o["missing_in_a"] == 0 and o["missing_in_b"] == 0, o
    return report


# vat_up's interest(2015): the VAT revenue turns the government balance
# positive, so e_interest sits on its ncpVuPow kink (new debt ~ 0) and interest
# is pinned by near-zero terms. GAMS's recorded level (IPOPT's default tol
# under NLPEC, as the baseline) is 0.08386719; at it e_FundG's residual is
# 4.7e-7, at Python's 0.08379126 it is 4.7e-10. A scratch GAMS run with IPOPT
# tol 1e-12 gives 0.0837912640471 (Python: rel 2e-11). Re-recording with a
# tighter tolerance, or an exclusion, is the maintainer's decision.
OPEN = {("vat_up", YEAR): {("interest", YEAR, ())}}


@pytest.mark.parametrize("year", ["2014", YEAR])
def test_matches_gams_shock(shocked, year: str, request) -> None:  # noqa: ANN001
    name = shocked[0]
    if (name, year) in OPEN:
        request.applymarker(
            pytest.mark.xfail(strict=True, reason=f"{name}: interest, see OPEN")
        )
    report = _report(shocked, year)
    o = report.overall
    assert o["passed"] == o["cells"], (name, year, o, _failed(report))


def test_only_the_open_cells_are_off(shocked) -> None:  # noqa: ANN001
    """Where a cell is open (OPEN), it is the only one off the tolerance."""
    name = shocked[0]
    for (shock, year), cells in OPEN.items():
        if shock != name:
            continue
        report = _report(shocked, year)
        off = {f[:3] for f in _failed(report)}
        assert off == cells, (name, year, _failed(report))
        o = report.overall
        assert o["cells"] - o["passed"] == len(cells), o


def _floors() -> dict[str, float]:
    return {v.name: v.tol.abs_floor for v in Mapping.builtin("manage").variables}


def _lower(levels: dict) -> dict:
    return {k.lower(): v for k, v in levels.items()}


def test_shock_moves_the_model(shocked) -> None:  # noqa: ANN001
    name, exercise, _ = shocked
    model = exercise.model
    base = _lower(gams_levels(_base_gdx(), YEAR))
    gams = _lower(gams_levels(shock_gdx(name), YEAR))
    ours = {
        n.lower(): {gams_cell(n, k): v for k, v in model.values(n, YEAR).items()}
        for n in families(model)
    }
    held = set()
    for n in families(model):
        held |= {(n.lower(), gams_cell(n, k)) for k in model.fixed_cells(n, YEAR)}
    free = {(n, k) for n, cells in ours.items() for k in cells} - held
    floors = {k.lower(): v for k, v in _floors().items()}

    def moves(levels: dict) -> tuple:
        best: tuple = (0.0, None)
        for var, key in free:
            b = base.get(var, {}).get(key, 0.0)
            s = levels.get(var, {}).get(key, 0.0)
            d = abs(s - b) / max(abs(b), floors.get(var, 1.0e-8))
            if d > best[0]:
                best = (d, (var, key, b, s))
        return best

    ours_d, gams_d = moves(ours), moves(gams)
    print(f"\n{name}: moves ours {ours_d}, GAMS {gams_d}")
    assert ours_d[0] > MOVES * REL, (name, ours_d)
    assert gams_d[0] > MOVES * REL, (name, gams_d)


def test_closure_is_the_shock_files(shocked) -> None:  # noqa: ANN001
    name, *_ = shocked
    base = load_bau(_base_gdx()).fixed_2015
    shock = load_bau(shock_gdx(name)).fixed_2015

    def cells(fixed: dict) -> set[tuple[str, tuple]]:
        return {
            (n.lower(), tuple(e for e in k if e != ""))
            for n, c in fixed.items()
            for k in c
        }

    added, released = cells(shock) - cells(base), cells(base) - cells(shock)
    hold = {(v.lower(), k) for v, k in hold_cells(SHOCKS[name], load_bau(_base_gdx()))}
    assert released == set()
    assert added == hold, (name, sorted(added ^ hold))
