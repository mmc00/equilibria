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
  released;
- ``test_shock_stays_economic[<name>]``: no quantity or price changes sign (no
  reference; it sets each shock's step count).

The shock runs are recorded with IPOPT at tol 1e-10 (run_shock.sh): at the
default 1e-8 vat_up's interest(2015) is loose by 9.1e-4 (see its source.yaml).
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
from equilibria.templates.manage.shocks import (
    SHOCKS,
    hold_cells,
    shock_exercise,
    sign_flips,
)
from equilibria.templates.manage.steps import members
from equilibria.templates.manage.template import ManageTemplate

YEAR = "2015"
NAMES = tuple(SHOCKS)
REL = 1.0e-6
# PROVISIONAL, not a maintainer decision: a shock must move some free cell by
# more than this many times the tolerance, in our run and in GAMS's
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


@pytest.mark.parametrize("year", ["2014", YEAR])
def test_matches_gams_shock(shocked, year: str) -> None:  # noqa: ANN001
    name = shocked[0]
    report = _report(shocked, year)
    o = report.overall
    assert o["passed"] == o["cells"], (name, year, o, _failed(report))


def test_shock_stays_economic(shocked) -> None:  # noqa: ANN001
    """No reference: no free quantity or price whose 2014 level is strictly
    signed changes sign in 2015 (``shocks.sign_flips``). It is the rule that
    sets each shock's step count: tariff_half in 2 steps reaches a root with
    negative output (163 cells flip), in 3 it passes."""
    name, exercise, _ = shocked
    flips = sign_flips(exercise.model, "2014", YEAR)
    assert flips == [], (name, len(flips), flips[:5])


def test_tariff_shifters_make_timp_the_shock() -> None:
    """tariff_half shocks ``tImp`` (its shifters are not declared) where the
    file shocks ``tImpM0``: equal only while tImp = tImp0 in 2014, tImpD0 =
    tImpD1 = 0, tImpM1 = 1 and tmAll = 1 on the imports (as in GHA)."""
    base = load_bau(_base_gdx())
    lv = {n.lower(): v for n, v in base.base.items()}
    imports = sorted(members(base, "iImp"))
    get = lambda n, k=(): lv.get(n.lower(), {}).get(k, 0.0)  # noqa: E731
    assert get("tImpD0") == 0.0 and get("tImpM0") == 1.0 and get("tmAll") == 1.0
    for i in imports:
        assert get("tImpD1", (i,)) == 0.0, i
        assert get("tImpM1", (i,)) == 1.0, i
        assert get("tImp0", (i,)) == get("tImp", (i,)), i


def test_second_run_identical() -> None:
    """A second run of one exercise (a stepped shock) gives the same 2015
    vector, bit for bit: the step path starts anew in each run."""
    exercise = shock_exercise("tariff_half", ManageTemplate(bau_path=_base_gdx()))

    def vector() -> dict:
        exercise.run()
        m = exercise.model
        return {
            (n, k): m.value(n, k, YEAR)
            for n in m.var_names()
            for k in m.var_cells(n, YEAR)
        }

    assert vector() == vector()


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
