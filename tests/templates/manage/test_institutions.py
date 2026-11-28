"""MANAGE's institutions, government, funds and debt (design, groups E, F and G:
59 families, 174 rows), checked at the GAMS points with no solve.

``ManageIncome``, ``ManageGovernment`` and ``ManageFunds`` are built alone, the
other groups' variables fixed, and their rows are evaluated, divided as GAMS
divides them (``s()``; ``e_interest`` and ``e_debtNewT`` by
``max(1e-3, debtNewT.l(t-1), 1e-2·|ygov.l(t-1)|)``), at the 2015 solution, the
2014 base, GAMS's 2015 start point and a shaken point (every CONVERT column
moved), where each row must equal GAMS's own row (``gha2015_scalar.gms``).

The lags (``DebtStk.l(t-1)``, the history of ``avgDebtInt``, ``ygov.l(t-1)``
in ``e_interest``, the ``sign(t.l(t-1))`` of the rate rows) are fixed
variables ``<var>_lag`` at their 2014 levels at every point, as in GAMS.

Four families do not hold at the 2014 base, and GAMS's own rows do not
either (``OFF_AT_2014``): ``e_DebtStk`` reads its own lag (the stock moves by
new debt less principal); ``e_debtInterest`` charges interest on the stock
less new debt, while inical.inc:257 calibrates it on the whole stock;
``e_debtGDP`` is off by the ``+ 1.E-6`` of inical.inc:868; and ``e_FundF``
reads ``p_gammaFundF(2015)``, which GAMS never assigns (0): GAMS's 2015 row puts
``FundF`` at 1e-12 and is 1.0 at the 2014 levels (``funds.py``). The 2014 test
compares those four with GAMS's own rows at the 2014 point, every other row
with 0 (``e_rowtransfers`` holds in Python, whose instrument is at its 2014
level; GAMS's row reads the 2015 one).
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
    gams_rows,
    group_model,
    put_levels,
    shaken,
)

from equilibria.templates.manage.blocks import (
    FUNDS_FAMILIES,
    FUNDS_VARIABLES,
    GOVERNMENT_FAMILIES,
    GOVERNMENT_VARIABLES,
    INCOME_FAMILIES,
    INCOME_VARIABLES,
    INSTITUTION_FAMILIES,
)
from equilibria.templates.manage.calibration import (
    INSTITUTION_VARIABLES,
    VARIABLES,
    calibrate,
    to_arrays,
)
from equilibria.templates.manage.convert import ConvertRows, instance, read_dict
from equilibria.templates.manage.data import gams_levels, load_bau

COUNTS = {
    # E. institutions
    "e_yh": 1, "e_yhDsp": 1, "e_savh": 1, "e_pindh": 1, "e_aps": 1, "e_hhtr": 1,
    "e_yfh": 1, "e_entrY": 1, "e_savEntr": 1, "e_entrTr": 1, "e_dtransfers": 2,
    "e_rowtransfers": 2,
    # F. government
    "e_tPit": 1, "e_tCIT": 1, "e_tVat": 21, "e_tPaf": 31, "e_ygPit": 1,
    "e_ygCit": 1, "e_ygPaf": 58, "e_ygTotFacLand": 1, "e_ygTotFacNatres": 1,
    "e_ygTotFacLab": 1, "e_ygTotFacCap": 1, "e_ygTotpsb": 1, "e_ygTotPrd": 1,
    "e_ygTotPhn": 1, "e_ygTotExp": 1, "e_ygTotImp": 1, "e_ygTotEmi": 1,
    "e_ygTotEmiXP": 1, "e_ygTotPit": 1, "e_ygTotCit": 1, "e_ygTotVatDom": 1,
    "e_ygTotVatImp": 1, "e_ygTotPaf": 1, "e_ygTot": 1, "e_ygov": 1, "e_gtax": 1,
    "e_govTr": 1, "e_primaryBalance": 1, "e_fiscalBalance": 1, "e_govBalance": 1,
    "e_rgovBalance": 1,
    # G. funds and debt
    "e_FundT": 1, "e_FundP": 1, "e_FundPriceD": 1, "e_FundG": 1, "e_FundPrice": 1,
    "e_FundF": 1, "e_interest": 1, "e_debtNew": 2, "e_DebtStk": 2, "e_DebtStkT": 1,
    "e_debtGDP": 1, "e_debtPay": 2, "e_debtInterest": 2, "e_debtPrincipal": 2,
    "e_avgDebtInt": 2, "e_debtNewT": 1,
}  # fmt: skip

NON_PRODUCED = {"c-coa", "c-wol", "c-wht", "c-gas", "c-sgr", "c-c_b", "c-gdt"}

# rows that do not hold at the 2014 base, in GAMS as in Python (module doc)
OFF_AT_2014 = ("e_FundF", "e_DebtStk", "e_debtInterest", "e_debtGDP")

GMS = "gha2015_scalar.gms"


@pytest.fixture(scope="module")
def data(bau_path: Path):  # noqa: ANN201
    return load_bau(bau_path)


@pytest.fixture(scope="module")
def cal(data):  # noqa: ANN001, ANN201
    return calibrate(data)


@pytest.fixture(scope="module")
def pm(cal):  # noqa: ANN001, ANN201
    return group_model("institutions", cal)


def _rows(pm, data) -> dict[str, dict]:  # noqa: ANN001
    return gams_rows(pm, INSTITUTION_FAMILIES, data.base, data.params, data.sets)


def _worst(rows: dict[str, dict]) -> dict[str, float]:
    return {f: max(abs(r) for r in cells.values()) for f, cells in rows.items()}


def _gap(ours: dict[str, dict], theirs: dict) -> dict[str, float]:
    return {
        f: max(abs(r - theirs[(f, k)]) for k, r in rows.items())
        for f, rows in ours.items()
    }


def _param(data, name: str) -> str:  # noqa: ANN001
    return next(k for k in data.params if k.lower() == name.lower())


def test_instance_institutions(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    fams = (*INCOME_FAMILIES, *GOVERNMENT_FAMILIES, *FUNDS_FAMILIES)
    assert (len(INCOME_FAMILIES), len(GOVERNMENT_FAMILIES), len(FUNDS_FAMILIES)) == (
        12, 31, 16,
    )  # fmt: skip
    assert set(fams) == set(INSTITUTION_FAMILIES) == set(COUNTS)
    assert sum(COUNTS.values()) == 174
    gams = instance(read_dict(dict_path))
    ours = _rows(pm, data)
    assert {f: len(ours[f]) for f in COUNTS} == COUNTS
    for fam in INSTITUTION_FAMILIES:
        assert set(ours[fam]) == gams[fam], fam


def test_each_variable_declared_once() -> None:
    """ADR-0005: the three blocks declare disjoint variables, which are
    calibration's ``INSTITUTION_VARIABLES`` (their ``<var>_free`` masks), each
    at GAMS's domain."""
    blocks = (INCOME_VARIABLES, GOVERNMENT_VARIABLES, FUNDS_VARIABLES)
    names = [v for b in blocks for v in b]
    assert len(names) == len(set(names))
    assert set(names) == set(INSTITUTION_VARIABLES)
    for b in blocks:
        for var, dom in b.items():
            assert dom == VARIABLES[var], var


def test_instance_government(pm, data, dict_path: Path) -> None:  # noqa: ANN001
    """Review Focus 4: the rates of the 7 goods Ghana does not produce are free
    and pinned by their rate rows, ``e_tVat`` (21 rows) and ``e_tPaf`` (31);
    the free ``tVat`` cells of the Armington goods are GAMS's CONVERT columns
    (``tPaf``'s are ``test_trade.test_instance_agent_prices``')."""
    ours = _rows(pm, data)
    assert len(ours["e_tVat"]) == 21 and len(ours["e_tPaf"]) == 31
    assert {k[0] for k in ours["e_tVat"]} == NON_PRODUCED
    assert {k[0] for k in ours["e_tPaf"]} == NON_PRODUCED
    names = read_dict(dict_path)
    gams_free = {idx[:-1] for fam, idx in names.cols if fam == "tVat"}
    rate = pm.find_component("tVat")
    free = {k for k, v in rate.items() if not _fixed(v)}
    # the other free cells are of the 2 goods outside iArm, in no row
    arm = {i for (i,) in next(v for k, v in data.sets.items() if k.lower() == "iarm")}
    assert {k for k in free if k[0] in arm} == gams_free == set(ours["e_tVat"])


def test_free_cells_are_gams_columns(pm, run_dir: Path) -> None:  # noqa: ANN001
    """The cells of the group's variables that are free in Python and enter a
    row of the group are exactly the CONVERT columns of those variables that
    enter GAMS's rows of the group: no cell GAMS holds fixed is free here, and
    none GAMS leaves free is fixed (the system stays square)."""
    names = read_dict(run_dir / "gha2015_dict.txt")
    rows = ConvertRows.from_gms(run_dir / GMS)
    declared = {v.lower() for v in INSTITUTION_VARIABLES}
    gams: set[tuple[str, tuple[str, ...]]] = set()
    for (fam, _), src in zip(names.rows, rows.sources, strict=True):
        if fam in INSTITUTION_FAMILIES:
            for j in re.findall(r"x\[(\d+)\]", src):
                var, idx = names.cols[int(j) - 1]
                if var.lower() in declared:
                    gams.add((var.lower(), idx[:-1]))
    ours: set[tuple[str, tuple[str, ...]]] = set()
    for fam in INSTITUTION_FAMILIES:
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


def _fixed(v) -> bool:  # noqa: ANN001
    """Fixed by equal bounds, as the blocks fix a cell."""
    return v.fixed or (v.lb is not None and v.lb == v.ub)


def _variables(expr):  # noqa: ANN001, ANN202
    from pyomo.core.expr.visitor import identify_variables

    return identify_variables(expr, include_fixed=True)


def test_institutions_residuals_2015(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    worst = _worst(_rows(pm, data))
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_institutions_residuals_2014(pm, cal, data, run_dir: Path) -> None:  # noqa: ANN001
    """Every row holds at the 2014 base but ``OFF_AT_2014``, which equal GAMS's
    own rows there (``e_FundF`` is 1.0: module doc)."""
    put_levels(pm, cal, cal.base)
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, OFF_AT_2014, base_columns(run_dir, data))
    assert abs(theirs[("e_FundF", ())] - 1.0) < 1e-9, theirs
    gap = _gap({f: ours[f] for f in OFF_AT_2014}, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap
    worst = _worst({f: r for f, r in ours.items() if f not in OFF_AT_2014})
    assert all(w <= SOLUTION_FLOOR for w in worst.values()), worst


def test_institution_rows_are_gams_rows_at_the_start(
    pm,
    cal,
    data,
    run_dir: Path,
    bau_path: Path,  # noqa: ANN001
) -> None:
    """At GAMS's 2015 start point each row equals GAMS's own row."""
    put_levels(pm, cal, to_arrays(convert_point(run_dir, bau_path, GMS), cal.sets))
    ours = _rows(pm, data)
    theirs = convert_rows(run_dir, GMS, INSTITUTION_FAMILIES)
    assert max(abs(r) for r in theirs.values()) > 1e-3  # off the solution
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_institution_rows_are_gams_rows_off_every_solution(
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
    theirs = convert_rows(run_dir, GMS, INSTITUTION_FAMILIES, levels)
    off = {f: max(abs(theirs[(f, k)]) for k in rows) for f, rows in ours.items()}
    assert all(v > 1e-4 for v in off.values()), off
    gap = _gap(ours, theirs)
    assert all(g <= SOLUTION_FLOOR for g in gap.values()), gap


def test_fundF_at_the_2014_shifter_is_caught(cal, data, bau_path: Path) -> None:  # noqa: ANN001
    """The e_FundF mystery: the 2015 row reads ``p_gammaFundF(2015)`` = 0
    (never assigned). A block that read the 2014 shifter (30.6, inical.inc:1751)
    puts FundF on the foreign-lending curve and misses GAMS's 2015 solution
    (FundF = 1e-12) by the whole 2014 flow."""
    cells = data.params[_param(data, "p_gammaFundF")]
    assert set(cells) == {("2014",)}  # no 2015 record: 0
    wrong = replace(
        cal, values={**cal.values, "p_gammaFundF": np.asarray(cells[("2014",)])}
    )
    pm = group_model("institutions", wrong)
    put_levels(pm, wrong, to_arrays(gams_levels(bau_path, "2015"), wrong.sets))
    worst = _worst(gams_rows(pm, ("e_FundF",), data.base, data.params, data.sets))
    assert worst["e_FundF"] > 0.5, worst


def test_lags_are_the_2014_levels(pm, cal, data, bau_path: Path) -> None:  # noqa: ANN001
    """``DebtStk.l(t-1)`` is a fixed lag cell: put at the 2015 stock instead of
    the 2014 one, e_DebtStk and e_debtPrincipal miss GAMS's 2015 solution."""
    put_levels(pm, cal, to_arrays(gams_levels(bau_path, "2015"), cal.sets))
    lag = pm.find_component("debtStk_lag")
    stock = pm.find_component("debtStk")
    kept = {k: lag[k].value for k in lag}
    try:
        for k in lag:
            lag[k].set_value(stock[k].value, skip_validation=True)
        worst = _worst(
            gams_rows(pm, ("e_DebtStk", "e_debtPrincipal"), data.base, data.params)
        )
        assert min(worst.values()) > 1e3 * SOLUTION_FLOOR, worst
    finally:
        for k, v in kept.items():
            lag[k].set_value(v, skip_validation=True)


def test_guard_rejects_fiscal_responsibility(data) -> None:  # noqa: ANN001
    """The fiscal rule of e_govTr (model.inc:1840) is not written."""
    params = {**data.params, _param(data, "ifFiscalResp"): {(): 1.0}}
    with pytest.raises(NotImplementedError, match="ifFiscalResp"):
        calibrate(replace(data, params=params))


def test_guard_rejects_markups(data) -> None:  # noqa: ANN001
    """The markup income of e_entrY (endogenous technology, model.inc:1902) is
    not written."""
    params = {**data.params, _param(data, "p_markup"): {("a-pdr", "2015"): 0.1}}
    with pytest.raises(NotImplementedError, match="p_markup"):
        calibrate(replace(data, params=params))


def test_guard_rejects_a_free_import_tax(data) -> None:  # noqa: ANN001
    """GHA fixes every tariff; a free one would need e_tImp (model.inc:2604),
    which is not written."""
    name = next(k for k in data.fixed if k.lower() == "timp")
    cells = dict(data.fixed[name])
    del cells[(*next(iter(data.base[name])), "2015")]
    with pytest.raises(NotImplementedError, match="tImp"):
        calibrate(replace(data, fixed={**data.fixed, name: cells}))


def test_guard_rejects_a_free_rate_at_a_zero_level(data) -> None:  # noqa: ANN001
    """The guard reads the cells the rows read, not only the non-zero levels:
    a free tExp cell of iExp fires it although ``data.base`` holds no level."""
    name = next(k for k in data.fixed if k.lower() == "texp")
    sets = {k.lower(): v for k, v in data.sets.items()}
    good = sets["iexp"][0][0]
    cells = {k: v for k, v in data.fixed[name].items() if k[:-1] != (good,)}
    base_name = next((k for k in data.base if k.lower() == "texp"), None)
    base = dict(data.base)
    if base_name:
        base[base_name] = {
            k: v for k, v in data.base[base_name].items() if k != (good,)
        }
    with pytest.raises(NotImplementedError, match="tExp"):
        calibrate(replace(data, fixed={**data.fixed, name: cells}, base=base))


def test_guard_rejects_a_forward_looking_debt_stock(data) -> None:  # noqa: ANN001
    """e_DebtStk reads the 2014 stock as a number unless 2014 is in tNext
    (model.inc:2101)."""
    name = next(k for k in data.sets if k.lower() == "tnext")
    sets = {**data.sets, name: (("2014",), ("2015",))}
    with pytest.raises(NotImplementedError, match="tNext"):
        calibrate(replace(data, sets=sets))
