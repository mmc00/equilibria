"""MANAGE's make matrix and trade (design, groups B and C: 18 families, 2,045
rows), checked at the GAMS points with no solve.

``ManageMake``, ``ArmingtonDual``, ``CETDual``, ``AgentPrices`` and
``ManageBorder`` are built alone, the other groups' variables fixed, and their
rows are evaluated, divided as GAMS divides them (``s()``), at:

- the 2015 GAMS solution (``gams_levels(bau, "2015")``, solve units): at most
  the floor of GAMS's own rows at its solution;
- the 2014 base, where no trade row reads a lag (``e_x`` reads the 2014 level
  ``p.l(t0)``, a parameter): the calibration identity;
- GAMS's 2015 start point (``gha2015_scalar.gms``), off the solution, and a
  point where every column is moved off it (``shaken``): each row equals GAMS's
  own CONVERT row. At the start most trade rows still hold (volumes grow by one
  factor, prices stay), so the shaken point is the one that tests every form.

The row instance of each family must equal GAMS's (``gha2015_dict.txt``).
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

from equilibria.templates.manage.blocks import TRADE_FAMILIES
from equilibria.templates.manage.calibration import calibrate, to_arrays
from equilibria.templates.manage.convert import instance, read_dict
from equilibria.templates.manage.data import gams_levels, load_bau

COUNTS = {
    # B. make matrix (205)
    "e_x": 51, "e_xp": 51, "e_p": 51, "e_xs": 51, "e_ElecMix": 1,
    # C. trade (1,840)
    "e_pma": 57, "e_pda": 51, "e_xat": 58, "e_xdd": 51, "e_xm": 57, "e_pa": 58,
    "e_paf": 1199, "e_xds": 51, "e_eds": 50, "e_ps": 51, "e_pe": 50,
    "e_pwe": 50, "e_pwm": 57,
}  # fmt: skip

# the goods Ghana neither produces nor exports (design, "Periods and recipe")
NON_PRODUCED = {"c-coa", "c-wol", "c-wht", "c-gas", "c-sgr", "c-c_b", "c-gdt"}


@pytest.fixture(scope="module")
def data(bau_path: Path):  # noqa: ANN201
    return load_bau(bau_path)


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


@pytest.fixture(scope="module")
def pm(cal):  # noqa: ANN001, ANN201
    return group_model("trade", cal)


def test_instance_trade(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    assert set(TRADE_FAMILIES) == set(COUNTS)
    assert sum(COUNTS.values()) == 2045
    gams = instance(read_dict(dict_path))
    ours = gams_rows(pm, TRADE_FAMILIES, data.base, data.params)
    assert {f: len(ours[f]) for f in COUNTS} == COUNTS
    for fam in TRADE_FAMILIES:
        assert set(ours[fam]) == gams[fam], fam


def test_instance_agent_prices(pm, dict_path: Path) -> None:  # noqa: ANN001
    """``e_paf`` has GAMS's 1,199 rows, and ``tPaf`` is free exactly where GAMS
    leaves it free (a column of the CONVERT model): the 31 cells of the 7 goods
    Ghana does not produce (plan, Review Focus 4)."""
    names = read_dict(dict_path)
    gams_free = {idx[:-1] for fam, idx in names.cols if fam == "tPaf"}
    rate = pm.find_component("tPaf")
    free = {k for k, v in rate.items() if v.lb is None or v.lb != v.ub}
    assert len(pm.find_component("e_paf_con")) == 1199
    assert free == gams_free
    assert len(free) == 31
    assert {i for i, _ in free} == NON_PRODUCED


def test_finite_make_elasticity_is_not_written(data) -> None:  # noqa: ANN001
    """GHA's make matrix is linear (p_omegaP = +Inf for every active activity);
    a finite elasticity on a row of the instance names its cell."""
    name = next(k for k in data.params if k.lower() == "p_omegap")
    cells = {**data.params[name], ("a-pdr",): 2.0}
    cal = calibrate(replace(data, params={**data.params, name: cells}))
    with pytest.raises(NotImplementedError, match="a-pdr"):
        group_model("trade", cal)


def _finite_cell(data, param: str, set_name: str):  # noqa: ANN001, ANN202
    """``data`` with a finite elasticity ``param`` on the first good of a set."""
    name = next(k for k in data.params if k.lower() == param.lower())
    good = sorted(k[0] if isinstance(k, tuple) else k for k in data.sets[set_name])[0]
    cells = {**data.params[name], (good,): 2.0}
    return good, calibrate(replace(data, params={**data.params, name: cells}))


def test_finite_supply_elasticity_is_not_written(data) -> None:  # noqa: ANN001
    """ManageMake writes only the +Inf branch of ``e_ps``'s sigmaS: a finite one
    on a good of the instance names its cell."""
    good, cal = _finite_cell(data, "p_sigmaS", "iact")
    with pytest.raises(NotImplementedError, match=good):
        group_model("trade", cal)


def test_finite_import_elasticity_is_not_written(data) -> None:  # noqa: ANN001
    """ManageBorder writes only the +Inf branch of ``e_pwm``: a finite omegaM on
    an imported good names its cell."""
    good, cal = _finite_cell(data, "p_omegaM", "iimp")
    with pytest.raises(NotImplementedError, match=good):
        group_model("trade", cal)


def test_guard_rejects_a_share_outside_the_armington_set(data) -> None:  # noqa: ANN001
    """ArmingtonDual writes a row where a share is non-zero, GAMS where the good
    is in iDom / iImp / iArm: calibrate refuses data where the two part."""
    name = next(k for k in data.params if k.lower() == "p_ad")
    cells = {**data.params[name], ("c-wht", "2014"): 0.5, ("c-wht", "2015"): 0.5}
    with pytest.raises(ValueError, match="iDom"):
        calibrate(replace(data, params={**data.params, name: cells}))


def _worst(rows: dict[str, dict]) -> dict[str, float]:
    return {f: max(abs(r) for r in cells.values()) for f, cells in rows.items()}


def test_trade_residuals_2015(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    worst = _worst(gams_rows(pm, TRADE_FAMILIES, data.base, data.params))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_trade_residuals_2014(pm, cal, data) -> None:  # noqa: ANN001
    put_levels(pm, cal, cal.base)
    worst = _worst(gams_rows(pm, TRADE_FAMILIES, data.base, data.params))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_trade_rows_are_gams_rows_at_the_start(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """Off the solution too: at GAMS's 2015 start point each row equals GAMS's
    own row (``gha2015_scalar.gms``), within the floor. The start keeps the
    upstream quirk of resLastYear.inc:393 (``tPaf`` copied only for exported
    goods): the 31 free ``tPaf`` cells start at 0, so their ``e_paf`` rows are
    off by the 2014 rate."""
    gms = "gha2015_scalar.gms"
    point = convert_point(run_dir, bau_path, gms)
    names = read_dict(run_dir / "gha2015_dict.txt")
    free = {idx[:-1] for fam, idx in names.cols if fam == "tPaf"}
    assert all(point["tPaf"].get(k, 0.0) == 0.0 for k in free)
    assert any(data.base["tPaf"].get(k, 0.0) != 0.0 for k in free)
    put_levels(pm, cal, to_arrays(point, cal.sets))
    ours = gams_rows(pm, TRADE_FAMILIES, data.base, data.params)
    theirs = convert_rows(run_dir, gms, TRADE_FAMILIES)
    assert max(abs(r) for r in theirs.values()) > 1.0  # the point is off the solution
    gap = {
        f: max(abs(r - theirs[(f, k)]) for k, r in rows.items())
        for f, rows in ours.items()
    }
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_trade_rows_are_gams_rows_off_every_solution(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """Every free column moved off GAMS's start by a fixed pattern: no family
    holds there, and each of our rows, divided as GAMS divides it, must still
    equal GAMS's own row."""
    gms = "gha2015_scalar.gms"
    levels = shaken(run_dir, gms)
    put_levels(
        pm, cal, to_arrays(convert_point(run_dir, bau_path, gms, levels), cal.sets)
    )
    ours = gams_rows(pm, TRADE_FAMILIES, data.base, data.params)
    theirs = convert_rows(run_dir, gms, TRADE_FAMILIES, levels)
    off = {f: max(abs(theirs[(f, k)]) for k in rows) for f, rows in ours.items()}
    assert all(v > 1e-4 for v in off.values()), off
    gap = {
        f: max(abs(r - theirs[(f, k)]) for k, r in rows.items())
        for f, rows in ours.items()
    }
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap
