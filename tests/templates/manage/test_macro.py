"""MANAGE's capital, macro closure and demography (design, groups H, J and K:
33 families, 40 rows), checked at the GAMS points with no solve.

``ManageCapital``, ``ManageMacro`` and ``ManageDemography`` are built alone, the
other groups' variables fixed, and their rows are evaluated, divided as GAMS
divides them (``s()``; ``e_savf`` by ``|totImp.l + totExp.l|/2``, ``e_walras``
by ``|bot.l| + |savf.l·er.l|``, all at 2014), at the 2015 solution, the 2014
base, GAMS's 2015 start point and a shaken point (every CONVERT column moved),
where each row must equal GAMS's own row (``gha2015_scalar.gms``).

The closure is not in the blocks: it is which cells are fixed. ``er`` (the
numeraire), ``rgdpmp`` (the GDP target) and ``savfGDP`` are fixed in 2015 and
``chixFacL``, ``kstock`` and ``popAge`` free (``<var>_free``, from GAMS's
bounds), so ``e_rgdpmp`` sets ``chixFacL`` and ``e_kstock``, ``e_popAge`` and
``e_Birth`` are pins.

The lags (``kstock.l(t-1)``, ``depr.l(t-1)``, ``prodInv.l(t-1)`` in
``e_kstock``, ``popAge.l(age-1,t-1)`` in ``e_popAge``, ``pop.l("P1564",t-1)``
in ``e_Birth``, ``ygov.l(t-1)`` in ``e_inv``) are fixed variables ``<var>_lag``
at their 2014 levels at every point, as in GAMS.

Six families do not hold at the 2014 base in GAMS's own rows. Three read a
2015 driver as a number, in Python as in GAMS (``OFF_AT_2014``): ``e_kstock``
(this year's stock is last year's ``kstocke``: 0.083), ``e_popAge`` and
``e_Birth`` (``drate`` and ``brateU``, fixed variables GAMS holds at 2015 only:
0.030 and 0.026); they are compared with GAMS's own rows at the 2014 point.
Three read ``rgdpmp``, which GAMS's 2015 rows fold at the 2015 target
(``e_rgdpmp``, ``e_pgdpmp``, ``e_rshrGDPGov``: 0.0218, 0.0213, 0.0218); in
Python ``rgdpmp`` is a fixed cell at its 2014 level there, so they hold, and
``test_rows_are_gams_rows_at_the_2014_point`` puts the fixed cells at 2015 to
compare them with GAMS's own rows.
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
    CAPITAL_FAMILIES,
    CAPITAL_VARIABLES,
    DEMOGRAPHY_FAMILIES,
    DEMOGRAPHY_VARIABLES,
    MACRO_FAMILIES,
    MACRO_GROUP_FAMILIES,
    MACRO_VARIABLES,
)
from equilibria.templates.manage.calibration import (
    MACRO_GROUP_VARIABLES,
    VARIABLES,
    calibrate,
    to_arrays,
)
from equilibria.templates.manage.convert import ConvertRows, instance, read_dict
from equilibria.templates.manage.data import gams_levels, load_bau

COUNTS = {
    # H. capital
    "e_inv": 1, "e_prodInv": 1, "e_kstocke": 1, "e_rorc": 1, "e_rore": 1,
    "e_ror": 1, "e_kaps": 1, "e_depr": 1, "e_kstock": 1, "e_grK": 1,
    "e_trent": 1, "e_trentAvg": 1, "e_atCap": 1,
    # J. macro
    "e_totexp": 1, "e_rtotexp": 1, "e_pexp": 1, "e_totimp": 1, "e_rtotimp": 1,
    "e_pimp": 1, "e_gdpmp": 1, "e_rgdpmp": 1, "e_pgdpmp": 1, "e_savf": 1,
    "e_rshrGDPGov": 1, "e_walras": 1, "e_BOT": 1, "e_BOTGdp": 1, "e_cpi": 1,
    # K. demography
    "e_popAge": 2, "e_Birth": 1, "e_pop": 4, "e_hpop": 1, "e_deprate": 4,
}  # fmt: skip

# rows that read a 2015 driver as a number, in GAMS as in Python (module doc)
OFF_AT_2014 = ("e_kstock", "e_popAge", "e_Birth")
# rows GAMS's 2015 model folds at the 2015 GDP target (module doc)
READ_THE_TARGET = ("e_rgdpmp", "e_pgdpmp", "e_rshrGDPGov")

GMS = "gha2015_scalar.gms"
OTHER_GROUPS = ("production", "trade", "final_demand", "factors", "institutions")


@pytest.fixture(scope="module")
def data(bau_path: Path):  # noqa: ANN201
    return load_bau(bau_path)


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


@pytest.fixture(scope="module")
def pm(cal):  # noqa: ANN001, ANN201
    return group_model("macro", cal)


def _rows(pm, data, families=MACRO_GROUP_FAMILIES) -> dict[str, dict]:  # noqa: ANN001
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


def test_instance_macro(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    fams = (*CAPITAL_FAMILIES, *MACRO_FAMILIES, *DEMOGRAPHY_FAMILIES)
    assert (
        len(CAPITAL_FAMILIES), len(MACRO_FAMILIES), len(DEMOGRAPHY_FAMILIES)
    ) == (13, 15, 5)  # fmt: skip
    assert set(fams) == set(MACRO_GROUP_FAMILIES) == set(COUNTS)
    assert sum(COUNTS.values()) == 40
    gams = instance(read_dict(dict_path))
    ours = _rows(pm, data)
    assert {f: len(ours[f]) for f in COUNTS} == COUNTS
    for fam in MACRO_GROUP_FAMILIES:
        assert set(ours[fam]) == gams[fam], fam


def test_each_variable_declared_once(cal) -> None:  # noqa: ANN001
    """ADR-0005: the three blocks declare disjoint variables, which are
    calibration's ``MACRO_GROUP_VARIABLES`` at GAMS's domains, and no other
    group declares any of them."""
    blocks = (CAPITAL_VARIABLES, MACRO_VARIABLES, DEMOGRAPHY_VARIABLES)
    names = [v for b in blocks for v in b]
    assert len(names) == len(set(names))
    assert set(names) == set(MACRO_GROUP_VARIABLES)
    for b in blocks:
        for var, dom in b.items():
            assert dom == VARIABLES[var], var
    for group in OTHER_GROUPS:
        both = declared_by(group, cal) & set(names)
        assert not both, (group, sorted(both))


def test_ginv_rows_follow_the_fixed_investment(pm, cal) -> None:  # noqa: ANN001
    """Government investment is fixed at 0 in the 2015 solve
    (``xfd.fx(oa,tt) $ (yf.l(oa,tt-1) eq 0) = 0``, iterloop.inc:199): no
    ``e_rshrGDPGov(i-ginv)`` row (``xfd.range ne 0``, model.inc:3328), and
    ``xfd(i-ginv)`` enters ``e_prodInv`` as the constant 0."""
    oa = cal.sets["oa"]
    assert cal.values["xfd_free"][oa.index("i-ginv")] == 0
    cell = pm.find_component("xfd")["i-ginv"]
    assert cell.lb == cell.ub == 0.0


def _fixed(v) -> bool:  # noqa: ANN001
    """Fixed by equal bounds, as the blocks fix a cell."""
    return v.fixed or (v.lb is not None and v.lb == v.ub)


def _variables(expr):  # noqa: ANN001, ANN202
    from pyomo.core.expr.visitor import identify_variables

    return identify_variables(expr, include_fixed=True)


def _no_vintage(var: str, key: tuple[str, ...]) -> tuple[str, ...]:
    """A GAMS key without its vintage index, which Python drops."""
    dom = next(d for v, d in VARIABLES.items() if v.lower() == var.lower())
    return tuple(e for d, e in zip(dom, key, strict=True) if d != "v")


def test_free_cells_are_gams_columns(pm, run_dir: Path) -> None:  # noqa: ANN001
    """The cells of the group's variables that are free in Python and enter a
    row of the group are exactly the CONVERT columns of those variables that
    enter GAMS's rows of the group (the system stays square)."""
    names = read_dict(run_dir / "gha2015_dict.txt")
    rows = ConvertRows.from_gms(run_dir / GMS)
    declared = {v.lower() for v in MACRO_GROUP_VARIABLES}
    gams: set[tuple[str, tuple[str, ...]]] = set()
    for (fam, _), src in zip(names.rows, rows.sources, strict=True):
        if fam in MACRO_GROUP_FAMILIES:
            for j in re.findall(r"x\[(\d+)\]", src):
                var, idx = names.cols[int(j) - 1]
                if var.lower() in declared:
                    gams.add((var.lower(), _no_vintage(var, idx[:-1])))
    ours: set[tuple[str, tuple[str, ...]]] = set()
    for fam in MACRO_GROUP_FAMILIES:
        for con in pm.find_component(f"{fam}_con").values():
            for v in _variables(con.body):
                name = v.parent_component().name
                if name.lower() in declared and not _fixed(v):
                    idx = v.index()
                    key = (
                        () if idx is None else idx if isinstance(idx, tuple) else (idx,)
                    )
                    ours.add((name.lower(), tuple(str(k) for k in key)))
    assert ours - gams == set(), sorted(ours - gams)[:5]
    assert gams - ours == set(), sorted(gams - ours)[:5]


def test_macro_residuals_2015(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    worst = _worst(_rows(pm, data))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_macro_residuals_2014(pm, cal, data, run_dir: Path) -> None:  # noqa: ANN001
    """Every row holds at the 2014 base but ``OFF_AT_2014``, which equal GAMS's
    own rows there (off by more than 1e-2: module doc)."""
    put_levels(pm, cal, cal.base)
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, OFF_AT_2014, base_columns(run_dir, data))
    off = {
        f: max(abs(v) for (g, _), v in theirs.items() if g == f) for f in OFF_AT_2014
    }
    assert all(v > 1e-2 for v in off.values()), off
    gap = _gap({f: ours[f] for f in OFF_AT_2014}, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap
    worst = _worst({f: r for f, r in ours.items() if f not in OFF_AT_2014})
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_rows_are_gams_rows_at_the_2014_point(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """GAMS's 2014 point in its 2015 rows: the free columns at their 2014
    levels, the fixed cells at 2015 (``rgdpmp`` at the target). Every row equals
    GAMS's own there, ``READ_THE_TARGET`` included (off by 2 %)."""
    levels = base_columns(run_dir, data)
    put_levels(
        pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS, levels), cal.sets)
    )
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, MACRO_GROUP_FAMILIES, levels)
    for fam in READ_THE_TARGET:
        assert max(abs(theirs[(fam, k)]) for k in ours[fam]) > 1e-2, fam
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_macro_rows_are_gams_rows_at_the_start(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """At GAMS's 2015 start point each row equals GAMS's own row."""
    put_levels(pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS), cal.sets))
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, MACRO_GROUP_FAMILIES)
    assert max(abs(r) for r in theirs.values()) > 1e-3  # off the solution
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_macro_rows_are_gams_rows_off_every_solution(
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
    theirs = convert_rows(run_dir, GMS, MACRO_GROUP_FAMILIES, levels)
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


def test_capital_lag_is_the_2014_stock(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    """``kstock.l(t-1)`` is a fixed lag cell: read at the 2015 stock instead of
    the 2014 one, e_kstock misses GAMS's 2015 solution by the year's growth."""
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    kept = _with_lag(pm, "kstock", {None: pm.find_component("kstock").value})
    try:
        worst = _worst(_rows(pm, data, ("e_kstock",)))
        assert worst["e_kstock"] > 1e-2, worst
    finally:
        _with_lag(pm, "kstock", kept)


def test_survivors_are_last_years_younger_cohort(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    """``e_popAge`` reads ``popAge.l(age-1, t-1)``, the next younger age class
    of last year (model.inc:2190-2196): read at its own age, both rows miss
    GAMS's 2015 solution."""
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    lag = pm.find_component("popAge_lag")
    own = {k: lag[k].value for k in lag}
    ages = cal.sets["age"]
    shifted = {ages[k]: own[ages[k - 1]] for k in range(1, len(ages))}
    kept = _with_lag(pm, "popAge", shifted)
    try:
        worst = _worst(_rows(pm, data, ("e_popAge",)))
        assert worst["e_popAge"] > 1e-2, worst
    finally:
        _with_lag(pm, "popAge", kept)


def test_birth_rate_of_the_solve_year(cal) -> None:  # noqa: ANN001
    """``brateU`` and ``drate`` are fixed variables GAMS holds at 2015 only:
    the 2015 rows read them there (no 2014 record)."""
    assert float(cal.values["brateU"]) == pytest.approx(1.0256789638305106, rel=1e-14)
    ages = cal.sets["age"]
    drate = dict(zip(ages, cal.values["drate"], strict=True))
    assert drate["P1564"] == 0.0 and drate["PLT15"] > 0 and drate["P65UP"] > 0


def test_guard_rejects_another_capital_account_closure(data) -> None:  # noqa: ANN001
    """e_savf and e_rore are written for savfExoRel (opt.inc:385), the value
    the GDX stores for GHA's closure."""
    name = _key("capAccClosure", data.params)
    params = {**data.params, name: {(): 1.65e303}}
    with pytest.raises(NotImplementedError, match="capAccClosure"):
        calibrate(replace(data, params=params))


def test_guard_rejects_stock_changes(data) -> None:  # noqa: ANN001
    """The stock-change terms of e_inv and e_gdpmp (``tdelst $ ifDelSt``) are
    not written."""
    params = {**data.params, _key("ifDelSt", data.params): {(): 1.0}}
    with pytest.raises(NotImplementedError, match="ifDelSt"):
        calibrate(replace(data, params=params))


def test_guard_rejects_forward_looking(data) -> None:  # noqa: ANN001
    """e_rore and e_kstock are written for ``ForwardLooking`` off."""
    params = {**data.params, _key("ifForwardLooking", data.params): {(): 1.0}}
    with pytest.raises(NotImplementedError, match="ifForwardLooking"):
        calibrate(replace(data, params=params))


def test_guard_rejects_a_rate_of_return_elasticity(data) -> None:  # noqa: ANN001
    """e_ror is written for ``epsRor.l(t0)`` = 0 (its ``1`` branch)."""
    name = _key("epsRoR", data.fixed)
    fixed = {**data.fixed, name: {("2014",): 0.5, ("2015",): 0.5}}
    base = {**data.base, _key("epsRoR", data.base): {(): 0.5}}
    with pytest.raises(NotImplementedError, match="epsRoR"):
        calibrate(replace(data, fixed=fixed, base=base))


def test_solve_year_drivers_are_fixed(data) -> None:  # noqa: ANN001
    """A free ``drate`` cell would be a column of its own, not a number."""
    name = _key("drate", data.fixed)
    cells = {k: v for k, v in data.fixed[name].items() if k[0] != "P65UP"}
    with pytest.raises(ValueError, match="drate"):
        calibrate(replace(data, fixed={**data.fixed, name: cells}))


def test_lags_are_base_levels(cal) -> None:  # noqa: ANN001
    for name in ("kstock", "depr", "prodInv", "popAge", "pop"):
        assert np.array_equal(cal.lag[f"{name}_lag"], cal.base[name]), name
