"""The comparison harness, with no tolerance: the reference fed as ours gives
0, one moved cell is the worst, a NaN raises, dead cells are counted."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.parity import (
    PENDING,
    TOL_WELFARE,
    cell_income,
    compare_run,
    read_reference,
)
from equilibria.templates.gtap6.reports import Result

CHG = {"del_taxrgc", "del_taxrpc", "del_taxriu", "del_taxrfu", "del_taxrout",
       "del_taxrexp", "del_taxrimp", "del_taxrinc", "del_indtaxr", "del_ttaxr",
       "DTBALi", "DTBAL", "DTBALR", "EV", "WEV"}  # fmt: skip


def _as_ours(ref: dict) -> Result:
    out = Result()
    for name, (_, x) in ref.items():
        if name in PENDING:
            continue
        if name in CHG:
            out[name] = ("chg", x.copy())
            out.levels[name] = np.ones_like(x)
        elif name.startswith("CNT") or name in ("EV_ALT", "WEV_ALT"):
            out[name] = ("lin", x.copy())
        else:
            out[name] = ("pct", 100.0 * np.log1p(x / 100.0))
    return out


def test_reference_as_ours_is_zero() -> None:
    d = load_gtap6("gtap6_3x3")
    ref = read_reference("gtap6_3x3", "tariff_std")
    gaps = compare_run(_as_ours(ref), d, "gtap6_3x3", "tariff_std")
    assert abs(gaps.worst(("pct", "div")).value) < 1e-12
    assert gaps.worst(("chg", "lin")).value == 0.0
    # 3x3: VFM = 0 in 24 cells (8 of them sluggish), VVA = 0 for cgds, VTWR = 0 in 11
    assert gaps.excluded == {"pfe": 24, "qfe": 24, "pmes": 15, "qoes": 15,
                             "pva": 3, "qva": 3, "qtmfsd": 11}  # fmt: skip
    assert gaps.pending == [] and PENDING == {}  # every variable is compared
    assert len(gaps.by_var) == 234


def test_one_moved_cell_is_the_worst() -> None:
    d = load_gtap6("gtap6_3x3")
    ref = read_reference("gtap6_3x3", "tariff_std")
    ours = _as_ours(ref)
    kind, raw = ours["qo"]
    raw = raw.copy()
    raw[5, 1] += 0.01  # qo(Food, EU_28): NSAV = 5 endowments first
    ours["qo"] = (kind, raw)
    gaps = compare_run(ours, d, "gtap6_3x3", "tariff_std")
    worst = gaps.worst(("pct", "div"))
    assert worst.cell == "qo(Food,EU_28)"
    x = ref["qo"][1][5, 1]
    assert worst.value == pytest.approx(100 * (1 + x / 100) * np.expm1(1e-4), rel=1e-9)


def test_nan_raises() -> None:
    d = load_gtap6("gtap6_3x3")
    ours = _as_ours(read_reference("gtap6_3x3", "tariff_std"))
    kind, raw = ours["y"]
    ours["y"] = (kind, np.full_like(raw, np.nan))
    with pytest.raises(ValueError, match="NaN"):
        compare_run(ours, d, "gtap6_3x3", "tariff_std")


def test_read_reference_leaves_out_the_corrsens_add_on(monkeypatch, tmp_path) -> None:
    """CORRSENS's sl4dump.har has four variables GTAP 6.2 does not: they are not
    part of the reference (MAR-326)."""
    from equilibria.babel.har.symbols import HeaderArray
    from equilibria.babel.har.writer import write_har
    from equilibria.templates.gtap6 import parity

    def var(key: str, name: str) -> HeaderArray:
        return HeaderArray(name=key, coeff_name=name, long_name=f"{name} # test",
                           array=np.zeros(1, dtype=np.float32), set_names=[],
                           set_elements=[])  # fmt: skip

    names = ["WEV", *sorted(parity.CORRSENS_ADDON)]
    write_har(tmp_path / "sl4dump.har",
              {f"{i:04d}": var(f"{i:04d}", n) for i, n in enumerate(names, 1)})  # fmt: skip
    monkeypatch.setattr(parity, "gemsim_run", lambda ds, ex: tmp_path)
    assert set(read_reference("gtap6_3x3", "endow_std")) == {"WEV"}
    assert {
        "COVERR_A",
        "COV_AOALL2",
        "COV_ESUBD2",
        "delunitysens",
    } == parity.CORRSENS_ADDON


def test_a_welfare_cell_is_judged_by_its_regions_income() -> None:
    d = load_gtap6("gtap6_3x3")
    ref = read_reference("gtap6_3x3", "tariff_std")
    sets, x = ref["CNTqimisr"]  # (commodity, source, region)
    income = cell_income(sets, x.shape, d)
    by_region = sum(v.sum(axis=0) for v in (d.vdpa, d.vipa, d.vdga, d.viga)) + d.save
    small, big = int(np.argmin(by_region)), int(np.argmax(by_region))
    # a flow between two regions is a share of the smaller one's income
    assert income[0, small, big] == income[0, big, small] == by_region[small]
    assert cell_income([], (), d) == pytest.approx(by_region.sum())

    def moved(share: float) -> list[str]:
        ours = _as_ours(ref)
        kind, raw = ours["CNTqimisr"]
        raw = raw.copy()
        raw[0, small, big] += share * by_region[small]
        ours["CNTqimisr"] = (kind, raw)
        return compare_run(ours, d, "gtap6_3x3", "tariff_std").over_tolerance()

    assert moved(0.5 * TOL_WELFARE) == []
    over = moved(2.0 * TOL_WELFARE)
    assert len(over) == 1 and over[0].startswith("CNTqimisr(")
