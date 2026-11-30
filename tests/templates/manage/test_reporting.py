"""MANAGE's emissions, land cover and reporting identities (design, groups L
and M: 26 families, 609 rows), checked at the GAMS points with no solve.

``ManageEmissions`` and ``ManageReporting`` are built alone, the other groups'
variables fixed, and their rows are evaluated, divided as GAMS divides them
(``s()``: the 2014 level of the variable it names, at least 1e-3; the shares,
intensities and ``e_builtUpArea`` are not scaled), at the 2015 solution, GAMS's
2014 point, its 2015 start point and a shaken point (every CONVERT column
moved), where each row must equal GAMS's own row (``gha2015_scalar.gms``).

Every row defines a variable no core row reads: the group is reporting only
(design, role R). The lags ``xfac.l(t-1)``, ``lCovArea.l(t-1)`` (e_lCovArea,
e_dCarbon) and ``rgdppc.l(t-1)`` (e_ggdppc) are fixed variables ``<var>_lag``
at their 2014 levels at every point, as in GAMS.
"""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from tests.templates.manage._helpers import (
    SOLUTION_FLOOR,
    base_columns,
    convert_point,
    convert_rows,
    declared_by,
    gams_rows,
    group_model,
    put_levels,
    shaken,
)

from equilibria.templates.manage.blocks import (
    EMISSION_FAMILIES,
    EMISSION_VARIABLES,
    REPORT_FAMILIES,
    REPORT_VARIABLES,
    REPORTING_GROUP_FAMILIES,
)
from equilibria.templates.manage.calibration import (
    INSTRUMENT_VARIABLES,
    REPORTING_VARIABLES,
    VARIABLES,
    calibrate,
    to_arrays,
)
from equilibria.templates.manage.convert import ConvertRows, instance, read_dict
from equilibria.templates.manage.data import gams_levels, load_bau
from equilibria.templates.manage.template import REPORTING_COLUMNS, REPORTING_FAMILIES

COUNTS = {
    # L. emissions, energy and land cover
    "e_emiComm": 185, "e_emiFact": 54, "e_emiProd": 7, "e_emiSecA": 151,
    "e_emiTot": 13, "e_emiGHG": 6, "e_emiInv": 117, "e_emiInt": 6,
    "e_dCarbon": 19, "e_lCovArea": 19, "e_builtUpArea": 4, "e_nrgInt": 1,
    "e_elyInt": 1,
    # M. reporting identities
    "e_rgdppc": 1, "e_ggdppc": 1, "e_gdpfc": 1, "e_rgdpfc": 1, "e_pgdpfc": 1,
    "e_rshrGDP": 4, "e_nshrGDP": 3, "e_GdpCompShr": 4, "e_GdpCompShrX": 1,
    "e_GdpCompShrM": 1, "e_SectTot": 1, "e_SectShr": 6, "e_dummy": 1,
}  # fmt: skip

GMS = "gha2015_scalar.gms"
OTHER_GROUPS = (
    "production", "trade", "final_demand", "factors", "institutions", "macro",
)  # fmt: skip


@pytest.fixture(scope="module")
def data(bau_path: Path):  # noqa: ANN201
    return load_bau(bau_path)


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


@pytest.fixture(scope="module")
def pm(cal):  # noqa: ANN001, ANN201
    return group_model("reporting", cal)


def _rows(pm, data, families=REPORTING_GROUP_FAMILIES) -> dict[str, dict]:  # noqa: ANN001
    return gams_rows(pm, families, data.base, data.params, data.sets)


def _worst(rows: dict[str, dict]) -> dict[str, float]:
    return {f: max(abs(r) for r in cells.values()) for f, cells in rows.items()}


def _gap(ours: dict[str, dict], theirs: dict) -> dict[str, float]:
    return {
        f: max(abs(r - theirs[(f, k)]) for k, r in rows.items())
        for f, rows in ours.items()
    }


def _key(name: str, table) -> str:  # noqa: ANN001
    return next(k for k in table if k.lower() == name.lower())


def test_instance_reporting(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    assert (len(EMISSION_FAMILIES), len(REPORT_FAMILIES)) == (13, 13)
    assert set(REPORTING_GROUP_FAMILIES) == set(COUNTS) == REPORTING_FAMILIES
    assert sum(COUNTS.values()) == 609
    gams = instance(read_dict(dict_path))
    ours = _rows(pm, data)
    assert {f: len(ours[f]) for f in COUNTS} == COUNTS
    for fam in REPORTING_GROUP_FAMILIES:
        assert set(ours[fam]) == gams[fam], fam


def test_each_variable_declared_once(cal) -> None:  # noqa: ANN001
    """ADR-0005: the two blocks declare disjoint variables, which are
    calibration's ``REPORTING_VARIABLES`` at their domains, the columns of
    groups L and M among them; no other group, nor ManageInstruments, declares
    any of them."""
    names = [*EMISSION_VARIABLES, *REPORT_VARIABLES]
    assert len(names) == len(set(names))
    assert set(names) == set(REPORTING_VARIABLES)
    assert set(names) >= REPORTING_COLUMNS
    for block in (EMISSION_VARIABLES, REPORT_VARIABLES):
        for var, dom in block.items():
            assert dom == VARIABLES[var], var
    assert not set(names) & set(INSTRUMENT_VARIABLES)
    for group in OTHER_GROUPS:
        both = declared_by(group, cal) & set(names)
        assert not both, (group, sorted(both))


def _fixed(v) -> bool:  # noqa: ANN001
    return v.fixed or (v.lb is not None and v.lb == v.ub)


def _no_vintage(var: str, key: tuple[str, ...]) -> tuple[str, ...]:
    dom = next(d for v, d in VARIABLES.items() if v.lower() == var.lower())
    return tuple(e for d, e in zip(dom, key, strict=True) if d != "v")


def test_free_cells_are_gams_columns(pm, run_dir: Path) -> None:  # noqa: ANN001
    """The free cells of the group's variables that enter a row of the group
    are exactly the CONVERT columns of those variables in GAMS's rows."""
    from pyomo.core.expr.visitor import identify_variables

    names = read_dict(run_dir / "gha2015_dict.txt")
    rows = ConvertRows.from_gms(run_dir / GMS)
    declared = {v.lower() for v in REPORTING_VARIABLES}
    gams: set[tuple[str, tuple[str, ...]]] = set()
    for (fam, _), src in zip(names.rows, rows.sources, strict=True):
        if fam in REPORTING_GROUP_FAMILIES:
            for j in re.findall(r"x\[(\d+)\]", src):
                var, idx = names.cols[int(j) - 1]
                if var.lower() in declared:
                    gams.add((var.lower(), _no_vintage(var, idx[:-1])))
    ours: set[tuple[str, tuple[str, ...]]] = set()
    for fam in REPORTING_GROUP_FAMILIES:
        for con in pm.find_component(f"{fam}_con").values():
            for v in identify_variables(con.body, include_fixed=True):
                name = v.parent_component().name
                if name.lower() in declared and not _fixed(v):
                    idx = v.index()
                    key = (
                        () if idx is None else idx if isinstance(idx, tuple) else (idx,)
                    )
                    ours.add((name.lower(), tuple(str(k) for k in key)))
    assert ours - gams == set(), sorted(ours - gams)[:5]
    assert gams - ours == set(), sorted(gams - ours)[:5]
    assert {v for v, _ in gams} == {c.lower() for c in REPORTING_COLUMNS}


# Families checked against GAMS's own row at its 2015 solution rather than as
# an absolute residual: e_dCarbon has no 2014 level, so its scale is the floor
# 1e-3, and its row is rounding on terms of ~1e6 (carbCnt x lCovArea) times
# 1e3. GAMS's own CONVERT row there is 2.79e-9 (gha2015_solution.gms), ours at
# the GDX levels 2.98e-9: both at the floor, so the gap is what is compared.
AGAINST_GAMS_ROW = frozenset({"e_dCarbon"})


def test_reporting_residuals_2015(pm, cal, data, bau_path: Path, run_dir: Path) -> None:  # noqa: ANN001
    """Every row holds at GAMS's 2015 solution within the floor, but
    ``AGAINST_GAMS_ROW``, which equals GAMS's own row there within it."""
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    rows = _rows(pm, data)
    worst = _worst({f: r for f, r in rows.items() if f not in AGAINST_GAMS_ROW})
    assert set(worst) | AGAINST_GAMS_ROW == set(REPORTING_GROUP_FAMILIES)
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst
    theirs = convert_rows(run_dir, "gha2015_solution.gms", AGAINST_GAMS_ROW)
    gap = _gap({f: rows[f] for f in AGAINST_GAMS_ROW}, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_rows_are_gams_rows_at_the_2014_point(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """GAMS's 2014 point in its 2015 rows (free columns at 2014, fixed cells at
    2015): every row equals GAMS's own there."""
    levels = base_columns(run_dir, data)
    put_levels(
        pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS, levels), cal.sets)
    )
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, REPORTING_GROUP_FAMILIES, levels)
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_reporting_rows_are_gams_rows_at_the_start(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """At GAMS's 2015 start point each row equals GAMS's own row."""
    put_levels(pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS), cal.sets))
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, REPORTING_GROUP_FAMILIES)
    assert max(abs(r) for r in theirs.values()) > 1e-3  # off the solution
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_reporting_rows_are_gams_rows_off_every_solution(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """Every free column moved off GAMS's start: no family holds there (each
    is off by more than 1e-4), and each row still equals GAMS's."""
    levels = shaken(run_dir, GMS)
    put_levels(
        pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS, levels), cal.sets)
    )
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, REPORTING_GROUP_FAMILIES, levels)
    off = {f: max(abs(theirs[(f, k)]) for k in rows) for f, rows in ours.items()}
    assert all(v > 1e-4 for v in off.values()), off
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def _with_lag(pm, name: str, values: dict) -> dict:  # noqa: ANN001
    lag = pm.find_component(f"{name}_lag")
    kept = {k: lag[k].value for k in lag}
    for k, v in values.items():
        lag[k].set_value(v, skip_validation=True)
    return kept


def test_land_lag_is_the_2014_cover(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    """``lCovArea.l(t-1)`` is a fixed lag cell: read at the 2015 cover, the
    unmanaged land and the carbon stock changes miss GAMS's 2015 solution."""
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    cover = pm.find_component("lCovArea")
    kept = _with_lag(pm, "lCovArea", {k: cover[k].value for k in cover})
    try:
        worst = _worst(_rows(pm, data, ("e_lCovArea", "e_dCarbon")))
        assert all(w > 1e-4 for w in worst.values()), worst
    finally:
        _with_lag(pm, "lCovArea", kept)


def test_growth_reads_last_years_income(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    """``e_ggdppc`` reads ``rgdppc.l(t-1)``: at this year's level the growth
    row misses GAMS's 2015 solution."""
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    kept = _with_lag(pm, "rgdppc", {None: pm.find_component("rgdppc").value})
    try:
        worst = _worst(_rows(pm, data, ("e_ggdppc",)))
        assert worst["e_ggdppc"] > 1e-4, worst
    finally:
        _with_lag(pm, "rgdppc", kept)


def test_lags_are_base_levels(cal) -> None:  # noqa: ANN001
    for name in ("xfac", "lCovArea", "rgdppc"):
        assert np.array_equal(cal.lag[f"{name}_lag"], cal.base[name]), name


def test_guard_rejects_land_use_emissions(data) -> None:  # noqa: ANN001
    """e_emiLUCF (model.inc:3392) is not written: ``p_rhoEmiLnd`` must be 0."""
    name = _key("p_rhoEmiLnd", data.params)
    params = {**data.params, name: {("co2", "f-AEZ3", "a-pdr"): -1.0}}
    with pytest.raises(NotImplementedError, match="p_rhoEmiLnd"):
        calibrate(replace(data, params=params))


def test_guard_rejects_an_emission_tax(data) -> None:  # noqa: ANN001
    """e_rtEmi (model.inc:3420) has rows where ``tEmi`` is free or not 0."""
    name = _key("tEmi", data.fixed)
    cells = dict(data.fixed[name])
    key = next(k for k in cells if k[-1] == "2015")
    fixed = {**data.fixed, name: {**cells, key: 0.5}}
    with pytest.raises(NotImplementedError, match="tEmi"):
        calibrate(replace(data, fixed=fixed))


def test_guard_rejects_a_lucf_inventory(data) -> None:  # noqa: ANN001
    """The carbon term of e_emiInv (model.inc:3418) needs ghgInv "LUCF"."""
    name = _key("ghgInv", data.sets)
    sets = {**data.sets, name: (*data.sets[name], ("LUCF",))}
    with pytest.raises(NotImplementedError, match="LUCF"):
        calibrate(replace(data, sets=sets))


def test_guard_rejects_exogenous_land_cover_change(data) -> None:  # noqa: ANN001
    """``p_exolCovAreaChg`` of e_lCovArea (model.inc:3470) is not written."""
    name = _key("p_exolCovAreaChg", data.params)
    params = {**data.params, name: {("f-AEZ3", "cropLand", "2015"): 1.0}}
    with pytest.raises(NotImplementedError, match="p_exolCovAreaChg"):
        calibrate(replace(data, params=params))


def test_guard_rejects_an_unknown_inventory_source(data) -> None:  # noqa: ANN001
    """``p_ghgInvAlloc``'s third index is a good of emSrc, a factor of actFp or
    "EmiXP" (e_emiInv's three sums, model.inc:3410-3416): anything else raises."""
    name = _key("p_ghgInvAlloc", data.params)
    cells = {**data.params[name], ("agri", "co2", "c-pdr", "a-pdr"): 1.0}
    with pytest.raises(ValueError, match="p_ghgInvAlloc"):
        calibrate(replace(data, params={**data.params, name: cells}))
