"""MANAGE's final demand (design, group D: 13 families, 139 rows), checked at
the GAMS points with no solve.

The demand tree (a second ``CESTree``: ``e_xak``, ``e_pxak``, ``e_xaoa``), the
household CDE (``CDEDemand``) and ``ManageFinalDemand`` (``e_xakf``, ``e_pf``,
``e_pfh``, ``e_yf``) are built alone, the other groups' variables fixed, and
their rows are evaluated, divided as GAMS divides them, at the 2015 solution,
the 2014 base, GAMS's 2015 start point and a shaken point (every CONVERT column
moved), where each row must equal GAMS's own row (``gha2015_scalar.gms``).
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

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

from equilibria.templates.manage.blocks import FINAL_DEMAND_FAMILIES
from equilibria.templates.manage.calibration import calibrate, to_arrays
from equilibria.templates.manage.convert import instance, read_dict
from equilibria.templates.manage.data import gams_levels, load_bau

COUNTS = {
    "e_cdeInt": 9, "e_consScale": 1, "e_xakh": 9, "e_uh": 1, "e_mmuh": 1,
    "e_xakShr": 14, "e_pfh": 1, "e_xakf": 5, "e_pf": 2, "e_xak": 7,
    "e_pxak": 21, "e_xaoa": 65, "e_yf": 3,
}  # fmt: skip


@pytest.fixture(scope="module")
def data(bau_path: Path):  # noqa: ANN201
    return load_bau(bau_path)


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


@pytest.fixture(scope="module")
def pm(cal):  # noqa: ANN001, ANN201
    return group_model("final_demand", cal)


def _worst(rows: dict[str, dict]) -> dict[str, float]:
    return {f: max(abs(r) for r in cells.values()) for f, cells in rows.items()}


def test_instance_final_demand(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    assert set(FINAL_DEMAND_FAMILIES) == set(COUNTS)
    assert sum(COUNTS.values()) == 139
    gams = instance(read_dict(dict_path))
    ours = gams_rows(pm, FINAL_DEMAND_FAMILIES, data.base)
    assert {f: len(ours[f]) for f in COUNTS} == COUNTS
    for fam in FINAL_DEMAND_FAMILIES:
        assert set(ours[fam]) == gams[fam], fam


def _param(data, name: str) -> str:  # noqa: ANN001
    return next(k for k in data.params if k.lower() == name.lower())


def test_guard_rejects_a_nest_share_outside_conscont(data) -> None:  # noqa: ANN001
    """CESTree writes an e_xak row where p_afk is non-zero, GAMS over consCont
    (model.inc:2303): an extra share is refused."""
    name = _param(data, "p_afk")
    extra = {("h-hhold", "enerGas", "HousEner", y): 0.1 for y in ("2014", "2015")}
    with pytest.raises(ValueError, match="e_xak: .* 1 extra"):
        calibrate(replace(data, params={**data.params, name: {
            **data.params[name], **extra}}))  # fmt: skip


def test_guard_rejects_a_conscont_row_with_no_share(data) -> None:  # noqa: ANN001
    """... and a consCont row with no share (GAMS writes xak = 0 there, CESTree
    no row) is refused too."""
    name = _param(data, "p_afk")
    cells = {
        k: v for k, v in data.params[name].items() if k[:2] != ("i-CGDS", "privTrs")
    }
    with pytest.raises(ValueError, match="e_xak: .* 1 missing"):
        calibrate(replace(data, params={**data.params, name: cells}))


def test_guard_rejects_a_leaf_share_outside_xaact(data) -> None:  # noqa: ANN001
    name = _param(data, "p_af")
    extra = {("g-govt", "c-pdr", "crops", y): 0.2 for y in ("2014", "2015")}
    with pytest.raises(ValueError, match="e_xaoa"):
        calibrate(replace(data, params={**data.params, name: {
            **data.params[name], **extra}}))  # fmt: skip


def test_guard_rejects_an_energy_shifter(data) -> None:  # noqa: ANN001
    """The demand tree does not write ``(1 + lambdaNRG)`` on energy goods
    (model.inc:2321, 2343): it must be 0 in the data."""
    fixed = {**data.fixed, "lambdaNRG": {("2014",): 0.0, ("2015",): 0.05}}
    with pytest.raises(NotImplementedError, match="lambdaNRG"):
        calibrate(replace(data, fixed=fixed))


def test_final_demand_residuals_2015(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    worst = _worst(gams_rows(pm, FINAL_DEMAND_FAMILIES, data.base))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_final_demand_residuals_2014(pm, cal, data) -> None:  # noqa: ANN001
    put_levels(pm, cal, cal.base)
    worst = _worst(gams_rows(pm, FINAL_DEMAND_FAMILIES, data.base))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def _gap(ours: dict[str, dict], theirs: dict) -> dict[str, float]:
    return {
        f: max(abs(r - theirs[(f, k)]) for k, r in rows.items())
        for f, rows in ours.items()
    }


def test_final_demand_rows_are_gams_rows_at_the_start(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """At GAMS's 2015 start point each row equals GAMS's own row."""
    gms = "gha2015_scalar.gms"
    put_levels(pm, cal, to_arrays(convert_point(run_dir, bau_path, gms), cal.sets))
    ours = gams_rows(pm, FINAL_DEMAND_FAMILIES, data.base)
    theirs = convert_rows(run_dir, gms, FINAL_DEMAND_FAMILIES)
    assert max(abs(r) for r in theirs.values()) > 1e-3  # off the solution
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_final_demand_rows_are_gams_rows_off_every_solution(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """Every free column moved off GAMS's start: no family holds there, and
    each of our rows, divided as GAMS divides it, still equals GAMS's."""
    gms = "gha2015_scalar.gms"
    levels = shaken(run_dir, gms)
    # e_mmuh depends on mmuh/hpop, so a common factor would cancel: move mmuh
    names = read_dict(run_dir / "gha2015_dict.txt")
    for j, (fam, _) in enumerate(names.cols, start=1):
        if fam == "mmuh":
            levels[j] *= 1.5
    put_levels(
        pm, cal, to_arrays(convert_point(run_dir, bau_path, gms, levels), cal.sets)
    )
    ours = gams_rows(pm, FINAL_DEMAND_FAMILIES, data.base)
    theirs = convert_rows(run_dir, gms, FINAL_DEMAND_FAMILIES, levels)
    # every family off by far more than the floor
    off = {f: max(abs(theirs[(f, k)]) for k in rows) for f, rows in ours.items()}
    assert all(v > 1e-4 for v in off.values()), off
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap
