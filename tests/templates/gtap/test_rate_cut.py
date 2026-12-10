"""``rate_cut``: RunGTAP's ``Shock tms = rate% X`` as explicit ``tms`` cells.

The oracle reads the tariff rate straight from nus333's ``basedata.har`` (VMSB, VCIF),
not through ``GTAPParameters``: t = VMSB/VCIF - 1, and the power changes by
100 [(1 + (1 + X/100) t) / (1 + t) - 1] (the rule ``make_cmf.py`` checks against
RunGTAP's ``tms.shk`` for GTAPCOUR).
"""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.babel.har.reader import read_har
from equilibria.gtap import load
from equilibria.sources import dataset_dir
from equilibria.templates.gtap.rate_cut import rate_cut


@pytest.fixture(scope="module")
def params():
    return load("nus333")


@pytest.fixture(scope="module")
def rate() -> dict[tuple[str, str, str], float]:
    """t(i, s, d) from basedata.har, keyed by its own set elements."""
    har = read_har(dataset_dir("nus333") / "basedata.har", ["VMSB", "VCIF"])
    vmsb, vcif = (np.asarray(har[h].array, dtype=float) for h in ("VMSB", "VCIF"))
    comm, src, dst = har["VMSB"].set_elements
    return {
        (i, s, d): vmsb[a, b, c] / vcif[a, b, c] - 1.0
        for a, i in enumerate(comm)
        for b, s in enumerate(src)
        for c, d in enumerate(dst)
        if vcif[a, b, c] > 0
    }


def test_rate_cut_matches_the_formula_on_basedata(params, rate) -> None:
    got = rate_cut(params, [("ROW", "USA")], -30.0)
    want = {
        (i, s, d): 100 * ((1 + 0.7 * t) / (1 + t) - 1)
        for (i, s, d), t in rate.items()
        if (s, d) == ("ROW", "USA") and t != 0.0
    }
    assert set(got) == set(want) == {("AGR", "ROW", "USA"), ("MFG", "ROW", "USA")}
    for cell, v in want.items():
        assert got[cell] == pytest.approx(v, rel=1e-12)


def test_elimination_removes_the_whole_tariff(params, rate) -> None:
    """rate% -100: the power goes to 1, a change of 100 (1/(1+t) - 1)."""
    got = rate_cut(params, [("USA", "ROW")], -100.0, commodities=["MFG"])
    t = rate[("MFG", "USA", "ROW")]
    assert got == {
        ("MFG", "USA", "ROW"): pytest.approx(100 * (1 / (1 + t) - 1), rel=1e-12)
    }


def test_zero_tariff_cells_are_left_out(params, rate) -> None:
    """SER from ROW to USA pays no tariff (VMSB = VCIF): a 0 % change is no cell."""
    assert rate[("SER", "ROW", "USA")] == 0.0
    assert ("SER", "ROW", "USA") not in rate_cut(params, [("ROW", "USA")], -50.0)


def test_labels_take_any_case(params) -> None:
    assert rate_cut(params, [("row", "usa")], -30.0, commodities=["mfg"]).keys() == {
        ("MFG", "ROW", "USA")
    }


@pytest.mark.parametrize(
    "pairs, commodities, word",
    [([("ROW", "XXX")], None, "XXX"), ([("ROW", "USA")], ["FISH"], "FISH")],
)
def test_unknown_label_is_named(params, pairs, commodities, word) -> None:
    with pytest.raises(ValueError, match=word):
        rate_cut(params, pairs, -30.0, commodities=commodities)
