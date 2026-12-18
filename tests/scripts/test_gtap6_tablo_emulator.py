"""The GTAP 6.2 TABLO emulator (scripts/gtap6_tablo/tablo_emulator.py) on
gtap6_3x3: it reads every statement of gtap.tab, its uncondensed system is
square in the run's closure, it converges in its own step counts, it is
homogeneous, and it reproduces GEMSIM's recorded tariff_unemp run.

The numbers are measured once (design measurement.md, "Cross-injection") and
typed here; they pin the emulator, not the template's tolerance."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.parity import dead_cells, read_reference

# a unique module name: scripts/horridge_simple has a tablo_emulator.py too
_PATH = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "gtap6_tablo"
    / "tablo_emulator.py"
)
_SPEC = importlib.util.spec_from_file_location("gtap6_tablo_emulator", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
emu = importlib.util.module_from_spec(_SPEC)
sys.modules["gtap6_tablo_emulator"] = emu
_SPEC.loader.exec_module(emu)


@pytest.fixture(scope="module")
def tariff() -> Any:
    return emu.emulator_for("gtap6_3x3", "tariff_unemp")


def test_the_tablo_is_read_whole() -> None:
    tab = emu.read_tablo(emu.model_tab())
    kinds = list(tab.var_kind.values())
    assert len(tab.var_dom) == 243  # 234 in sl4dump.har + 9 omitted by gtap.sti
    assert sum(1 for s in tab.stmts if s.kind == "equation") == 210
    assert (kinds.count("chg"), kinds.count("lin")) == (15, 47)
    assert set(emu.OMITTED) <= set(tab.var_dom)


def test_square_in_the_unemp_closure(tariff: Any) -> None:
    endo = int((~tariff.exo).sum())
    assert endo == len(tariff.row_names)
    # the one swap: pfactreal(UnSkLab,EU_28) exogenous, qo(UnSkLab,EU_28) not
    assert tariff.exo[tariff.col("pfactreal", ("UnSkLab", "EU_28"))]
    assert not tariff.exo[tariff.col("qo", ("UnSkLab", "EU_28"))]


def test_converges_in_its_step_counts(tariff: Any) -> None:
    a = tariff.results(tariff.run((4, 6, 8)))
    b = tariff.results(tariff.run((8, 12, 16)))
    pct = [n for n, k in tariff.tab.var_kind.items() if k == "pct"]
    worst = max(float(np.abs(a[n] - b[n]).max()) for n in pct if a[n].size)
    assert worst < 1e-8  # measured 1.2e-9 points


def test_reproduces_gemsim_tariff_unemp(tariff: Any) -> None:
    res = tariff.results(tariff.run((8, 12, 16)))
    ref = read_reference("gtap6_3x3", "tariff_unemp")
    gaps = emu.compare(
        res, ref, tariff.tab.var_kind, dead_cells(load_gtap6("gtap6_3x3"))
    )
    # GEMSIM's Gragg 2-4-6 accuracy, the same cell as the template's worst gap
    # (GTAP 10A data, MAR-326; it was valuewu(Food) at 9.907e-6 on GTAP 11)
    assert gaps["pct"].cell == "qxs(Food,EU_28,ROW)"
    assert gaps["pct"].value == pytest.approx(1.2828e-5, rel=1e-3)


def test_numeraire_is_homogeneous() -> None:
    em = emu.emulator_for("gtap6_3x3", "numeraire_std")
    res = em.results(em.run((4, 6, 8)))
    assert np.allclose(res["pm"], 1.0, atol=1e-6)  # pfactwld = 1: every price
    assert float(np.abs(res["qo"]).max()) < 1e-6  # no quantity moves
