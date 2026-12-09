"""GTAPCOUR's template: the six closures (cells typed by hand from the
Command files), square in each, price homogeneity through the Cournot rows,
and the shocks its levels rows do not hold for."""

from __future__ import annotations

from typing import Any, cast

import pytest

from equilibria.core.exercise import Exercise
from equilibria.templates.gtap6.template import count_free_and_rows
from equilibria.templates.gtapcour.cmf import (
    CLOSURES,
    expected_cells,
    experiments,
    load_run,
    read_run,
)
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.template import (
    Gtapcour,
    gtapcour_path,
    refuse_shock,
)

DS = "gtapcour_28x3"
OLIG = ("mtp", "txt", "omn")  # three of the fifteen


def test_the_17_runs_and_their_closures() -> None:
    got = {e: load_run(DS, e).closure for e in experiments(DS)}
    assert got == {
        "endow_enfenr": "enfenr", "endow_nefenr": "nefenr",
        "exptax_enfenr": "enfenr", "exptax_nefenr": "nefenr",
        "ftenfenr": "enfenr", "ftenfetr": "enfetr", "ftnefenr": "nefenr",
        "ftnefetr": "nefetr", "ftneuntr": "neuntr",
        "mlenfenr": "enfenr", "mlenfetr": "enfetr", "mlenuntr": "enuntr",
        "mlnefenr": "nefenr", "mlnefetr": "nefetr", "mlneuntr": "neuntr",
        "prod_enfenr": "enfenr", "prod_nefenr": "nefenr",
    }  # fmt: skip


def test_shocks_read_from_the_command_files() -> None:
    assert load_run(DS, "endow_enfenr").shocks == {"qo": {("Capital", "MOR"): 5.0}}
    fta = load_run(DS, "ftnefenr").shocks["tms"]
    assert len(fta) == 15 and fta[("sgp", "EU", "MOR")] == -57.45
    prod = load_run(DS, "prod_nefenr").shocks["aoall"]
    assert set(prod) == {(j, "MOR") for j in load_gtapcour(DS).noli_sect}
    assert set(prod.values()) == {2.0}
    exp = load_run(DS, "exptax_enfenr").shocks["txs"]
    assert ("txt", "MOR", "EU") in exp and len(exp) == 9


@pytest.mark.parametrize("closure", CLOSURES)
def test_closure_cells(closure: Any) -> None:
    cells = expected_cells(closure, load_gtapcour(DS))
    entry, emp, tax = closure[:2], closure[2:4], closure[4:]
    for i in OLIG:
        for r in ("MOR", "EU", "ROW"):
            assert ("oscale", (i, r)) in cells
            assert ("mkupslack", (i, r)) in cells
            assert (("entryslack", (i, r)) in cells) == (entry == "en")
            assert (("firms", (i, r)) in cells) == (entry == "ne")
            assert ("aoall", (i, r)) not in cells
    assert ("aoall", ("grn", "MOR")) in cells
    assert ("aoall", ("CGDS", "ROW")) in cells
    assert ("qo", ("Capital", "MOR")) in cells
    assert ("qo", ("UnSkLab", "EU")) in cells
    assert (("qo", ("UnSkLab", "MOR")) in cells) == (emp == "fe")
    assert (("pfactreal", ("UnSkLab", "MOR")) in cells) == (emp == "un")
    assert ("pfactreal", ("UnSkLab", "EU")) not in cells
    assert (("tp", ("MOR",)) in cells) == (tax == "nr")
    assert (("del_ttaxr", ("MOR",)) in cells) == (tax == "tr")
    assert ("pfactwld", ()) in cells
    assert ("tms", ("txt", "EU", "MOR")) in cells
    assert ("qo", ("txt", "MOR")) not in cells


def test_unknown_closure_raises() -> None:
    with pytest.raises(ValueError, match="no closure"):
        expected_cells(cast("Any", "unnr"), load_gtapcour(DS))


def test_a_cmf_of_no_known_closure_raises(tmp_path) -> None:  # noqa: ANN001
    from equilibria.templates.gtapcour.cmf import gemsim_run

    text = (gemsim_run(DS, "ftenfenr") / "run.cmf").read_text()
    bad = tmp_path / "run.cmf"
    bad.write_text(text.replace("entryslack\n", "\n"))  # no entry switch
    with pytest.raises(ValueError, match="none of the six closures"):
        read_run(bad, load_gtapcour(DS))


@pytest.mark.parametrize("closure", CLOSURES)
def test_square(closure: Any) -> None:
    pm = Gtapcour(closure=closure).period_model()
    free, rows = count_free_and_rows(pm)
    assert free == rows == 22776


def test_homogeneity() -> None:
    """The numeraire up 1 %: every price and value up 1 %, no quantity and no
    Cournot variable moves (ZETA is a ratio of values, the markups ratios of
    prices)."""
    ex = Exercise(Gtapcour(closure="nefetr"), gtapcour_path(steps=1),
                  shock={"PFACTWLD": {(): 1.0}})  # fmt: skip
    ex.run()
    m = ex.model
    assert m is not None and ex.codes is not None
    for period, out in ex.codes.items():
        assert period == "base" or out["code"] == "optimal"
    dead = m.exogenous()
    for name in ("PM", "PS", "PFOB", "PMS"):
        for k, v in m.values(name, "step_1").items():
            if (name, k) in dead:
                continue
            assert v == pytest.approx(1.01 * m.value(name, k, "check"), rel=1e-9,
                                      abs=1e-14), (name, k)  # fmt: skip
    for name in ("QO", "QXS", "FIRMS", "QOF", "SCALE", "ZETA", "DELAST",
                 "AC_MARKUP", "MC_MARKUP", "ENTRYSLACK", "AOALL", "DEL_TTAXR"):  # fmt: skip
        for k, v in m.values(name, "step_1").items():
            if (name, k) in dead:
                continue
            c = m.value(name, k, "check")
            assert v == pytest.approx(c, rel=1e-9, abs=1e-12), (name, k)


@pytest.mark.parametrize(
    ("shock", "match"),
    [
        ({"OSCALE": {("txt", "MOR"): 1.0}}, "OSCALE.*exact only at its base"),
        ({"MKUPSLACK": {("txt", "MOR"): 1.0}}, "MKUPSLACK.*exact only at its base"),
        ({"AOSEC": {("txt",): 1.0}}, "AOSEC.*oligopoly"),
        ({"AVASEC": {("omn",): 1.0}}, "AVASEC.*oligopoly"),
        ({"AOREG": {("MOR",): 1.0}}, "AOREG.*oligopoly"),
        ({"AVAREG": {("EU",): 1.0}}, "AVAREG.*oligopoly"),
    ],
)
def test_shocks_the_levels_rows_do_not_hold_for(shock: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        refuse_shock(shock, load_gtapcour(DS).olig)


def test_shocks_the_levels_rows_hold_for() -> None:
    olig = load_gtapcour(DS).olig
    refuse_shock({"AOSEC": {("grn",): 1.0}, "AVASEC": {("CGDS",): 1.0},
                  "TMS": {("txt", "EU", "MOR"): -10.0}}, olig)  # fmt: skip


def test_the_shock_step_refuses_before_solving() -> None:
    ex = Exercise(Gtapcour(), gtapcour_path(steps=1),
                  shock={"OSCALE": {("txt", "MOR"): 1.0}})  # fmt: skip
    with pytest.raises(ValueError, match="OSCALE"):
        ex.run()


def test_gtapcour_rows_are_exact_at_base() -> None:
    """Every row GTAPCOUR adds or replaces holds at the calibrated base; only
    gtap6's own rows carry the HAR's float32 noise (income 1.2e-6)."""
    from equilibria.templates.manage.residuals import block_residuals

    pm = Gtapcour(closure="nefenr").period_model()
    families = ("e_zeta", "e_delast", "e_cdr", "e_scale", "e_qof", "e_cv", "e_acm",
                "e_mcm", "e_entry", "e_oscale", "e_del_ttaxr", "e_ps")  # fmt: skip
    res = block_residuals(pm, families)
    assert len(res["e_acm"]) == 45 and len(res["e_del_ttaxr"]) == 3
    worst = max(abs(r) for rows in res.values() for r in rows.values())
    assert worst < 1e-12


def test_the_shock_moves_by_equal_amounts_per_step() -> None:
    """GEMSIM's path: step k of K puts a shocked cell at start (1 + (k/K) pct),
    -50 % in two steps is 0.75 then 0.5 of the start, not 0.7071 then 0.5."""
    cell = ("txt", "EU", "MOR")
    ex = Exercise(Gtapcour(), gtapcour_path(steps=2), shock={"TMS": {cell: -50.0}})
    ex.run()
    m = ex.model
    assert m is not None
    start = m.value("TMS", cell, "check")
    assert m.value("TMS", cell, "step_1") == pytest.approx(0.75 * start, rel=1e-15)
    assert m.value("TMS", cell, "step_2") == pytest.approx(0.5 * start, rel=1e-15)
