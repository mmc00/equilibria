"""GTAP 6.2's template: square in both closures, the closure's cells fixed
(typed by hand from init.cmf and the unemp swap), and price homogeneity:
the numeraire run moves every price by 1 % and no quantity."""

from __future__ import annotations

from typing import Any, cast

import pytest

from equilibria.templates.gtap6.template import Gtap6, count_free_and_rows, run_exercise


@pytest.mark.parametrize("dataset", ["gtap6_3x3", "gtap6_10x7"])
@pytest.mark.parametrize("closure", ["std", "unemp"])
def test_square(dataset: str, closure: Any) -> None:
    pm = cast("Any", Gtap6(dataset=dataset, closure=closure).period_model())
    free, rows = count_free_and_rows(pm)
    assert free == rows


@pytest.mark.parametrize("closure", ["std", "unemp"])
def test_closure_cells(closure: Any) -> None:
    pm = cast("Any", Gtap6(dataset="gtap6_3x3", closure=closure).period_model())
    assert pm.QO["Capital", "EU_28"].fixed
    assert pm.QO["UnSkLab", "USA"].fixed
    assert pm.QO["UnSkLab", "EU_28"].fixed == (closure == "std")
    assert pm.PFACTREAL["UnSkLab", "EU_28"].fixed == (closure == "unemp")
    assert not pm.PFACTREAL["UnSkLab", "USA"].fixed
    assert pm.PFACTWLD.fixed
    assert pm.TMS["Food", "EU_28", "ROW"].fixed
    assert pm.AMS["EU_28", "imp", "Food.ROW"].fixed
    assert not pm.QO["Food", "USA"].fixed
    assert not pm.PM["Food", "USA"].fixed
    assert not pm.RORG.fixed


@pytest.mark.parametrize("closure", ["std", "unemp"])
def test_homogeneity(closure: str) -> None:
    ex = run_exercise("gtap6_3x3", f"numeraire_{closure}", steps=2)
    m = ex.model
    for period, out in ex.codes.items():
        assert period == "base" or out["code"] == "optimal"
    last = m.periods[-1]
    dead = m.exogenous()  # zero-data cells are fixed: nothing to move
    twin = {"PFT": "QFT"}  # a price of nothing (zero base quantity) is dead
    for name in ("PM", "PS", "PFOB", "PCIF", "PPT", "PFT"):
        for k, v in m.values(name, last).items():
            if (name, k) in dead or (
                name in twin and not m.value(twin[name], k, "base")
            ):
                continue
            c = m.value(name, k, "check")
            assert v == pytest.approx(1.01 * c, rel=1e-9, abs=1e-14), (name, k)
    for name in ("QO", "QXS", "QPT", "QFT", "QCGDS", "U", "UP", "UG"):
        for k, v in m.values(name, last).items():
            if (name, k) in dead:
                continue
            c = m.value(name, k, "check")
            assert v == pytest.approx(c, rel=1e-9, abs=1e-14), (name, k)
