"""MANAGE's factor markets (design, group I: 8 families, 1,131 rows), checked at
the GAMS points with no solve.

``ManageFactorSupply`` is built alone, the other groups' variables fixed, and
its rows are evaluated, divided as GAMS divides them (``s()``, which in
``e_xfmSup`` and ``e_pfmSup`` names a different variable by branch), at the
2015 solution, the 2014 base, GAMS's 2015 start point and a shaken point (every
CONVERT column moved), where each row must equal GAMS's own row
(``gha2015_scalar.gms``).

The supply tree reads ``atFmSup(fmAll, 'sumInst')``, the one domain rescale.inc
leaves out (only ``inst`` is rescaled, :74): read through ``to_solve_units`` it
is in solve units, and a reading that rescaled it too is caught by the CONVERT
comparison (``test_a_rescaled_sumInst_is_caught``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.templates.manage._helpers import (
    SOLUTION_FLOOR,
    convert_point,
    convert_rows,
    gams_rows,
    group_model,
    put_levels,
    shaken,
)

from equilibria.templates.manage.blocks import FACTOR_FAMILIES
from equilibria.templates.manage.calibration import calibrate, to_arrays
from equilibria.templates.manage.convert import instance, read_dict
from equilibria.templates.manage.data import gams_levels, load_bau

COUNTS = {
    "e_pxfac_preTax": 342, "e_xfacFp": 342, "e_xfmSup": 380, "e_pfmSup": 38,
    "e_pfmSupD": 16, "e_facty": 11, "e_kapy": 1, "e_unemp": 1,
}  # fmt: skip

GMS = "gha2015_scalar.gms"


@pytest.fixture(scope="module")
def data(bau_path: Path):  # noqa: ANN201
    return load_bau(bau_path)


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


@pytest.fixture(scope="module")
def pm(cal):  # noqa: ANN001, ANN201
    return group_model("factors", cal)


def _rows(pm, data) -> dict[str, dict]:  # noqa: ANN001
    return gams_rows(pm, FACTOR_FAMILIES, data.base, data.params, data.sets)


def _worst(rows: dict[str, dict]) -> dict[str, float]:
    return {f: max(abs(r) for r in cells.values()) for f, cells in rows.items()}


def _gap(ours: dict[str, dict], theirs: dict) -> dict[str, float]:
    return {
        f: max(abs(r - theirs[(f, k)]) for k, r in rows.items())
        for f, rows in ours.items()
    }


def test_instance_factors(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    assert set(FACTOR_FAMILIES) == set(COUNTS)
    assert sum(COUNTS.values()) == 1131
    gams = instance(read_dict(dict_path))
    ours = _rows(pm, data)
    assert {f: len(ours[f]) for f in COUNTS} == COUNTS
    for fam in FACTOR_FAMILIES:
        assert set(ours[fam]) == gams[fam], fam


def _param(data, name: str) -> str:  # noqa: ANN001
    return next(k for k in data.params if k.lower() == name.lower())


def test_guard_rejects_a_sticky_wage(data) -> None:  # noqa: ANN001
    """The sticky wage branch of e_xfmSup (model.inc:2814-2822) is not written."""
    params = {**data.params, _param(data, "p_stickyWage"): {("f-clerks",): 0.5}}
    with pytest.raises(NotImplementedError, match="p_stickyWage"):
        calibrate(replace(data, params=params))


def test_guard_rejects_the_short_run(data) -> None:  # noqa: ANN001
    """The intensive margin of e_xfacFp (model.inc:2745) is not written."""
    params = {**data.params, _param(data, "isShortRun"): {(): 1.0}}
    with pytest.raises(NotImplementedError, match="isShortRun"):
        calibrate(replace(data, params=params))


def test_guard_rejects_a_supply_shift_between_years(data) -> None:  # noqa: ANN001
    """p_gammaFmp is read at 2014; the solve reads it at 2015."""
    name = _param(data, "p_gammaFmp")
    cells = dict(data.params[name])
    key = next(k for k in cells if k[-1] == "2015")
    cells[key] *= 1.1
    with pytest.raises(ValueError, match="p_gammaFmp differs"):
        calibrate(replace(data, params={**data.params, name: cells}))


def test_guard_rejects_a_node_with_two_parents(data) -> None:  # noqa: ANN001
    """A nest with two parents for one factor would mix e_xfmSup's branches
    (model.inc:2808-2810): refused."""
    name = next(k for k in data.sets if k.lower() == "fmnesting")
    extra = ("a-pdr", "manuLab", "f-clerks")
    assert extra not in data.sets[name]
    sets = {**data.sets, name: (*data.sets[name], extra)}
    with pytest.raises(NotImplementedError, match="two parents"):
        calibrate(replace(data, sets=sets))


def test_factors_residuals_2015(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    worst = _worst(_rows(pm, data))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_factors_residuals_2014(pm, cal, data) -> None:  # noqa: ANN001
    put_levels(pm, cal, cal.base)
    worst = _worst(_rows(pm, data))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_factor_rows_are_gams_rows_at_the_start(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """At GAMS's 2015 start point each row equals GAMS's own row."""
    put_levels(pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS), cal.sets))
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, FACTOR_FAMILIES)
    assert max(abs(r) for r in theirs.values()) > 1e-3  # off the solution
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_factor_rows_are_gams_rows_off_every_solution(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """Every free column moved off GAMS's start: no family holds there, and
    each of our rows, divided as GAMS divides it, still equals GAMS's."""
    levels = shaken(run_dir, GMS)
    put_levels(
        pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS, levels), cal.sets)
    )
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, FACTOR_FAMILIES, levels)
    off = {f: max(abs(theirs[(f, k)]) for k in rows) for f, rows in ours.items()}
    assert all(v > 1e-4 for v in off.values()), off
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_a_rescaled_sumInst_is_caught(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """Review focus 2: ``atFmSup(.., 'sumInst')`` is not rescaled by rescale.inc.
    Reading it as if it were (divided by reScale, x2,529) leaves e_xfmSup's top
    rows off GAMS's by far more than the floor: the CONVERT comparison sees it."""
    point = to_arrays(convert_point(run_dir, bau_path, GMS), cal.sets)
    wrong = dict(point)
    wrong["atFmSup"] = np.asarray(point["atFmSup"]) / data.scale["reScale"]
    put_levels(pm, cal, wrong)
    gap = _gap(_rows(pm, data), convert_rows(run_dir, GMS, FACTOR_FAMILIES))
    assert gap["e_xfmSup"] > 1.0, gap


def test_a_sigmoid_kink_removed_is_caught(
    cal,
    data,
    bau_path: Path,  # noqa: ANN001
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Review item 3: a-oil sits on the sigmoid side of the kinked immobile
    supply (155) in 2015. A block built without the kink (the sigmoid pinned
    at 1 by a threshold far below any price) leaves a 2015 row off by far more
    than the floor, so a data change that moves oil off the kink fails here."""
    from equilibria.templates.manage.blocks import factors

    monkeypatch.setattr(factors, "KINK_PRICE", -1e3)
    pm = group_model("factors", cal)
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    worst = _worst(_rows(pm, data))
    assert max(worst.values()) > 1e3 * SOLUTION_FLOOR, worst
