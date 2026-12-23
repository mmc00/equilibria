"""GTAP 6.2's calibration: every row holds at base to the HAR's float32
noise, and only the rows that read both sides of a float32 identity are off
(income = expenditure, imports supplied = used, margins supplied = used)."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
import pyomo.environ as pyo
import pytest

from equilibria.templates.gtap6.calibration import SCALE, calibrate
from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.template import Gtap6


def _residuals(pm) -> dict[str, float]:  # noqa: ANN001
    out: dict[str, float] = {}
    for c in pm.component_data_objects(pyo.Constraint, active=True):
        r = abs(pyo.value(c.body) - pyo.value(c.upper))
        fam = c.parent_component().name
        out[fam] = max(out.get(fam, 0.0), r)
    return out


@pytest.mark.parametrize("dataset", ["gtap6_3x3", "gtap6_10x7"])
def test_rows_at_base(dataset: str) -> None:
    res = _residuals(Gtap6(dataset=dataset).period_model())
    off = {k for k, v in res.items() if v > 1e-12}
    assert off == {"e_y_con", "e_qim_con", "e_qst_con"}
    # scaled units: float32 noise of 1e6-USD data (regional income ~10 scaled,
    # float32 keeps ~7 digits); measured 2.2e-6 on the GTAP 10A gtap6_3x3 (e_y_con)
    assert max(res.values()) < 3e-6


def test_base_levels_3x3() -> None:
    cal = calibrate(load_gtap6("gtap6_3x3"))
    # VDFM(Food, Food, USA) = 401338.6875 in basedata.har (GTAP 10A), at prices 1
    k = cal.sets["FOWN"].index("Food.USA")
    leaf = cal.sets["HLEAF"].index("Food.dom")
    assert cal.base["QFS"][leaf, k] == pytest.approx(401338.6875 * SCALE)
    np.testing.assert_array_equal(cal.base["PM"], 1.0)
    # the government's Cobb-Douglas shares sum to 1 in every region
    np.testing.assert_allclose(cal.values["alpha_g"][1:, 0].sum(axis=0), 1.0)


def test_cet_rows_with_negative_sigma() -> None:
    """The sluggish endowments' CET is CESTree with sigma = ETRAE < 0
    (Decision 6a): at hand-made prices the CET's closed forms satisfy the
    tree's rows, revenue is exhausted and supply rises with its own price."""
    pm = cast("Any", Gtap6(dataset="gtap6_3x3").period_model())
    cal = calibrate(load_gtap6("gtap6_3x3"))
    o = "Land.EU_28"
    eta = -1.0  # ETRAE(Land), default.prm
    k = cal.sets["EOWN"].index(o)
    theta = cal.values["leaf_c"][:, 0, k]
    prices = np.array([1.1, 0.9, 1.05, 1.0])
    live = theta > 0
    p_tot = (theta[live] @ prices[live] ** (1 - eta)) ** (1 / (1 - eta))
    q_tot = 3.0
    q = theta * q_tot * (p_tot / prices) ** eta
    pm.PET["tot", o].set_value(p_tot)
    pm.QET["tot", o].set_value(q_tot)
    for j, name in enumerate(cal.sets["PROD"]):
        pm.PMES[name, o].set_value(prices[j])
        pm.QOES[name, o].set_value(q[j])
    rows = [pm.e_cPET_con["tot", o]] + [
        pm.e_cQOESEOWN_con[name, o]
        for j, name in enumerate(cal.sets["PROD"])
        if live[j]
    ]
    for c in rows:
        assert abs(pyo.value(c.body) - pyo.value(c.upper)) < 1e-12
    assert prices[live] @ q[live] == pytest.approx(p_tot * q_tot)
    j = int(np.flatnonzero(live)[0])
    assert q[j] / theta[j] > q_tot * (prices[j] < p_tot)  # own price up, supply up
