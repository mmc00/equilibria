"""ArmingtonDual, a two-source CES in share and dual-price form.

The rows are MANAGE-WB's ``e_xat``, ``e_xdd``, ``e_xm`` and ``e_pa``
(``data/manage/gams/inc/model.inc:2512-2539``), on a toy of two goods: ``g1``
has both sources, ``g2`` only imports. The toy calibration is written from the
CES identities, not from the block: the shares are what make each source's
demand hold at the base, ``ad = xd/xat·(pda/pa)^σ·γd^(1-σ)``. Off the base, the
block's rows must keep the value identity of a CES (Euler),
``pa·xat = pda·xd + pma·xm``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.trade import ArmingtonDual
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.residuals import block_residuals

GOODS = ("g1", "g2")
AGENTS = ("a1", "a2")
FAMILIES = ("e_xat", "e_xdd", "e_xm", "e_pa")
SIGMA = np.array([2.5, 4.0])
GAMMA_D = np.array([1.1, 1.0])
GAMMA_M = np.array([0.9, 1.2])


class Given(Block):
    """The variables the block uses and does not declare, at given levels."""

    name: str = "Given"
    given: dict[str, Any] = {}
    domains: dict[str, tuple[str, ...]] = {}

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        for var, value in self.given.items():
            variables[var] = Variable(
                name=var, value=np.asarray(value, dtype=float),
                domains=self.domains[var], domain="Reals",
                lower=-float("inf"), upper=float("inf"),
            )  # fmt: skip
        return []


def _base() -> dict[str, np.ndarray]:
    """Levels: g1 buys 30 domestic and 10 imported units, g2 only 5 imports."""
    xd = np.array([30.0, 0.0])
    xm = np.array([10.0, 5.0])
    pda = np.array([1.2, 1.0])
    pma = np.array([0.8, 1.5])
    xa = np.array([[25.0, 13.0], [5.0, 0.0]])  # demand by agent; xat its sum
    xat = xa.sum(axis=1)
    pa = (pda * xd + pma * xm) / xat  # the value identity at the base
    return {"xd": xd, "xm": xm, "pda": pda, "pma": pma, "xa": xa, "xat": xat, "pa": pa}


def _shares(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    ad = b["xd"] / b["xat"] * (b["pda"] / b["pa"]) ** SIGMA * GAMMA_D ** (1 - SIGMA)
    am = b["xm"] / b["xat"] * (b["pma"] / b["pa"]) ** SIGMA * GAMMA_M ** (1 - SIGMA)
    return {"ad": ad, "am": am}


def _build(sigma: np.ndarray = SIGMA) -> Any:
    b = _base()
    values = {
        **_shares(b),
        "sigma": sigma,
        "gammaMd": GAMMA_D,
        "gammaMm": GAMMA_M,
        "cells": (b["xa"] != 0).astype(float),
    }
    block = ArmingtonDual(
        values=values,
        start=b,
        good_set="G",
        agent_set="A",
        total="xat",
        domestic="xd",
        imports="xm",
        price="pa",
        domestic_price="pda",
        import_price="pma",
        demand="xa",
        demand_cells="cells",
        sigma="sigma",
        ad="ad",
        am="am",
        gamma_d="gammaMd",
        gamma_m="gammaMm",
    )
    model = Model(name="toy_armington")
    model.add_sets([ESet(name="G", elements=GOODS), ESet(name="A", elements=AGENTS)])
    model.add_block(block)
    model.add_block(
        Given(
            given={n: b[n] for n in ("pda", "pma", "xa")},
            domains={"pda": ("G",), "pma": ("G",), "xa": ("G", "A")},
        )
    )
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def test_armington_dual_one_source() -> None:
    """g2 has no domestic source: no e_xdd row, and its price row has one term
    (pda does not enter it); the base holds every row."""
    pm = _build()
    rows = block_residuals(pm, FAMILIES)
    assert set(rows["e_xdd"]) == {("g1",)}
    assert set(rows["e_xm"]) == {("g1",), ("g2",)}
    assert set(rows["e_xat"]) == set(rows["e_pa"]) == {("g1",), ("g2",)}
    assert max(abs(r) for cells in rows.values() for r in cells.values()) < 1e-12
    pm.pda["g2"].set_value(7.0, skip_validation=True)
    assert abs(block_residuals(pm, ("e_pa",))["e_pa"][("g2",)]) < 1e-12
    pm.pma["g2"].set_value(2.0, skip_validation=True)
    assert abs(block_residuals(pm, ("e_pa",))["e_pa"][("g2",)]) > 0.1


def test_armington_dual_keeps_the_value_identity_off_the_base() -> None:
    """New source prices and a new total: put pa, xd, xm where their rows hold,
    and the CES value identity pa·xat = pda·xd + pma·xm must follow."""
    pm = _build()
    pda, pma = {"g1": 1.5, "g2": 0.7}, {"g1": 0.6, "g2": 2.0}
    xat = {"g1": 47.0, "g2": 3.0}
    for g in GOODS:
        pm.pda[g].set_value(pda[g], skip_validation=True)
        pm.pma[g].set_value(pma[g], skip_validation=True)
        pm.xat[g].value = xat[g]
    # each row is "own variable == f(...)": its residual is the step to it
    for fam, var in (("e_pa", pm.pa), ("e_xdd", pm.xd), ("e_xm", pm.xm)):
        for (g,), r in block_residuals(pm, (fam,))[fam].items():
            var[g].value = var[g].value - r
    for g in GOODS:
        value = pm.pda[g].value * (pm.xd[g].value if g == "g1" else 0.0)
        value += pm.pma[g].value * pm.xm[g].value
        assert pm.pa[g].value * xat[g] == pytest.approx(value, rel=1e-12)


def test_armington_dual_rejects_a_unit_elasticity() -> None:
    with pytest.raises(NotImplementedError, match="g1"):
        _build(sigma=np.array([1.0, 4.0]))
