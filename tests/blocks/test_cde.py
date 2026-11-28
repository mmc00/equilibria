"""CDEDemand, a CDE household demand split into MANAGE-WB's rows.

The rows are ``e_cdeInt``, ``e_consScale``, ``e_xakh``, ``e_uh``, ``e_mmuh`` and
``e_xakShr`` (``data/manage/gams/inc/model.inc:2216-2257``). The toy point is
solved here from the CDE's own definition, the form GTAP writes
(``blocks/gtap/demand_utility.py``: ``eq_zcons`` 337-346, ``eq_xcshr`` 360-363,
``eq_uh`` 479-494), not from the block: utility is the root of
``Σ α·p^b·u^(e·b)·(y/pop)^(-b) = 1`` and the money metric the root of the same
sum at unit prices with ``y = mmuh``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.demand import CDEDemand
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.residuals import block_residuals

OWNERS = ("h1", "gov")
HOUSEHOLDS = ("h1",)
BUNDLES = ("food", "manu", "serv")
FAMILIES = ("e_cdeInt", "e_consScale", "e_xakh", "e_uh", "e_mmuh", "e_xakShr")

ALPHA = {"food": 0.9, "manu": 0.6, "serv": 0.35}
B = {"food": 0.85, "manu": 0.38, "serv": 0.1}
E = {"food": 0.39, "manu": 0.52, "serv": 1.4}
POP = 7.3
Y = 68.4  # household income
PRICE = {"food": 1.08, "manu": 0.93, "serv": 1.21}


class _Given(Block):
    """Declares the variables CDEDemand reads, as other blocks would."""

    name: str = "Given"

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        shapes = {
            "xak": (("oa", "k"), (len(OWNERS), len(BUNDLES))),
            "pxak": (("oa", "k"), (len(OWNERS), len(BUNDLES))),
            "yf": (("oa",), (len(OWNERS),)),
            "hpop": (("h",), (len(HOUSEHOLDS),)),
        }
        for name, (dom, shape) in shapes.items():
            variables[name] = Variable(
                name=name, value=np.ones(shape), domains=dom, domain="Reals"
            )
        return []


def _model() -> Any:
    no, nk = len(OWNERS), len(BUNDLES)
    cells = np.ones((no, nk))
    cells[OWNERS.index("gov"), BUNDLES.index("food")] = 0.0  # gov buys no food
    alpha = np.zeros((no, nk))
    alpha[0] = [ALPHA[k] for k in BUNDLES]
    alpha[1] = [0.0, 0.4, 0.6]
    values = {
        "akFact": cells,
        "p_akf": alpha,
        "bh": np.array([[B[k] for k in BUNDLES]]),
        "eh": np.array([[E[k] for k in BUNDLES]]),
    }
    model = Model(name="toy_cde")
    model.add_sets(
        [
            ESet(name="oa", elements=OWNERS),
            ESet(name="h", elements=HOUSEHOLDS),
            ESet(name="k", elements=BUNDLES),
        ]
    )
    model.add_block(_Given())
    model.add_block(
        CDEDemand(
            values=values,
            owner_set="oa",
            household_set="h",
            bundle_set="k",
            cells="akFact",
            lower=-float("inf"),
        )  # fmt: skip
    )
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def _gtap_zcons(k: str, u: float, p: float, y: float) -> float:
    """``eq_zcons`` (demand_utility.py:341-346): α·b·p^b·u^(e·b)·(y/pop)^(-b)."""
    return ALPHA[k] * B[k] * p ** B[k] * u ** (E[k] * B[k]) * (y / POP) ** (-B[k])


def _root(f: Any, lo: float, hi: float) -> float:
    """Bisection on a decreasing ``f`` with ``f(lo) > 0 > f(hi)``."""
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def _solved_point(pm: Any) -> dict[str, float]:
    """Utility, money metric, intermediate terms, demands and shares from the
    CDE's definition, put into ``pm``."""

    def gap(u: float, prices: dict[str, float], y: float) -> float:
        # eq_uh (demand_utility.py:479-494): Σ zcons/b = 1
        return sum(_gtap_zcons(k, u, prices[k], y) / B[k] for k in BUNDLES) - 1.0

    u = _root(lambda v: -gap(v, PRICE, Y), 1e-6, 1e6)
    unit = dict.fromkeys(BUNDLES, 1.0)
    mmu = _root(lambda m: gap(u, unit, m), 1e-6, 1e6)
    z = {k: _gtap_zcons(k, u, PRICE[k], Y) for k in BUNDLES}
    total = sum(z.values())
    xcshr = {k: z[k] / total for k in BUNDLES}  # eq_xcshr (:360-363)
    pm.uh["h1"].value, pm.mmuh["h1"].value = u, mmu
    pm.consScale["h1"].value = total
    pm.yf["h1"].value, pm.hpop["h1"].value = Y, POP
    for k in BUNDLES:
        pm.cdeInt["h1", k].value = z[k]
        pm.pxak["h1", k].value = PRICE[k]
        pm.xak["h1", k].value = xcshr[k] * Y / PRICE[k]
        pm.xakShr["h1", k].value = xcshr[k]
    pm.yf["gov"].value = 20.0
    for k, v in (("manu", 4.0), ("serv", 15.0)):
        pm.xak["gov", k].value, pm.pxak["gov", k].value = v, 1.1
        pm.xakShr["gov", k].value = 1.1 * v / 20.0
    return xcshr


def test_cde_budget_shares_sum_to_one() -> None:
    pm = _model()
    xcshr = _solved_point(pm)
    res = block_residuals(pm, FAMILIES)
    hh = {(o, k) for o in HOUSEHOLDS for k in BUNDLES}
    assert set(res["e_cdeInt"]) == hh and set(res["e_xakh"]) == hh
    assert set(res["e_xakShr"]) == hh | {("gov", "manu"), ("gov", "serv")}
    assert set(res["e_uh"]) == set(res["e_mmuh"]) == {("h1",)}
    worst = max(abs(r) for rows in res.values() for r in rows.values())
    assert worst < 1e-12
    spent = sum(pm.pxak["h1", k].value * pm.xak["h1", k].value for k in BUNDLES)
    assert spent == pytest.approx(Y, rel=1e-14)
    assert sum(pm.xakShr["h1", k].value for k in BUNDLES) == pytest.approx(1.0)
    assert sum(xcshr.values()) == pytest.approx(1.0)


def test_cde_matches_gtap_form() -> None:
    """At an arbitrary point, ``e_cdeInt`` is ``cdeInt - zcons`` and ``e_uh`` is
    ``1 - Σ zcons/b`` with GTAP's ``zcons`` (same numbers), and ``e_xakh`` is
    the demand at GTAP's budget share ``zcons/Σ zcons``."""
    pm = _model()
    u, y = 0.83, 55.0
    pm.uh["h1"].value, pm.yf["h1"].value, pm.hpop["h1"].value = u, y, POP
    scale = 0.0031
    pm.consScale["h1"].value = scale
    cde = {"food": 0.0012, "manu": 0.0009, "serv": 0.0004}
    for k in BUNDLES:
        pm.pxak["h1", k].value = PRICE[k]
        pm.cdeInt["h1", k].value = cde[k]
        pm.xak["h1", k].value = 10.0
    res = block_residuals(pm, FAMILIES)
    z = {k: _gtap_zcons(k, u, PRICE[k], y) for k in BUNDLES}
    for k in BUNDLES:
        got = res["e_cdeInt"][("h1", k)]
        assert got == pytest.approx(cde[k] - z[k], rel=1e-12, abs=1e-16), k
        demand = y / PRICE[k] * cde[k] / scale
        assert res["e_xakh"][("h1", k)] == pytest.approx(10.0 - demand, rel=1e-12)
    gtap_uh = sum(z[k] / B[k] for k in BUNDLES)  # with the block's cdeInt = z
    for k in BUNDLES:
        pm.cdeInt["h1", k].value = z[k]
    got = block_residuals(pm, ["e_uh"])["e_uh"][("h1",)]
    assert got == pytest.approx(1.0 - gtap_uh, rel=1e-12)
    assert abs(got) > 1e-3  # the point is off the utility level
