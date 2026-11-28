"""CETDual, a two-destination CET in share and dual-price form.

The rows are MANAGE-WB's ``e_xds``, ``e_eds`` and ``e_ps``
(``data/manage/gams/inc/model.inc:2660-2690``), on a toy of four goods: ``h1``
sold at home and abroad and ``h2`` at home only, both with a finite ω; ``h3``
(both) and ``h4`` (home only) with ω = +Inf, where the rows become price
equalities and the volume balance. The finite shares are written from the CET
identities, not from the block, ``gd = xd/(xs - st)·γd^(1+ω)·(ps/pd)^ω``; off the
base the finite rows must keep the CET value identity
``ps·(xs - st) = pd·xd + pe·xe``.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.trade import CETDual
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.residuals import block_residuals

GOODS = ("h1", "h2", "h3", "h4")
FAMILIES = ("e_xds", "e_eds", "e_ps")
INF = float("inf")
OMEGA = np.array([3.0, 2.0, INF, INF])
GAMMA_D = np.array([1.1, 1.0, 1.25, 0.8])
GAMMA_E = np.array([0.9, 1.0, 1.0, 1.0])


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
    xd = np.array([40.0, 12.0, 7.0, 9.0])
    xe = np.array([10.0, 0.0, 3.0, 0.0])
    st = np.array([2.0, 0.0, 1.0, 0.5])  # stock change, out of supply
    pd = np.array([1.2, 1.0, 0.8, 1.25])
    pe = np.array([0.9, 1.0, 1.0, 1.0])
    xs = xd + xe + st
    ps = (pd * xd + pe * xe) / (xs - st)  # finite goods: the value identity
    ps[2:] = GAMMA_D[2:] * pd[2:]  # infinite goods: the price equality
    return {"xd": xd, "xe": xe, "delst": st, "pd": pd, "pe": pe, "xs": xs, "ps": ps}


def _shares(b: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    finite = np.isfinite(OMEGA)
    w = np.where(finite, OMEGA, 0.0)
    out = b["xs"] - b["delst"]
    gd = b["xd"] / out * GAMMA_D ** (1 + w) * (b["ps"] / b["pd"]) ** w
    ge = b["xe"] / out * GAMMA_E ** (1 + w) * (b["ps"] / b["pe"]) ** w
    # an infinite good keeps a share only as the flag of its destinations
    return {"gd": np.where(finite, gd, 1.0), "ge": np.where(finite, ge, b["xe"] > 0)}


def _build() -> Any:
    b = _base()
    values = {**_shares(b), "omega": OMEGA, "gammaXd": GAMMA_D, "gammaXe": GAMMA_E}
    block = CETDual(
        values=values,
        start=b,
        good_set="G",
        total="xs",
        domestic="xd",
        exports="xe",
        price="ps",
        domestic_price="pd",
        export_price="pe",
        stock_change="delst",
        omega="omega",
        gd="gd",
        ge="ge",
        gamma_d="gammaXd",
        gamma_e="gammaXe",
    )
    model = Model(name="toy_cet")
    model.add_sets([ESet(name="G", elements=GOODS)])
    model.add_block(block)
    model.add_block(
        Given(
            given={n: b[n] for n in ("xs", "xd", "pe", "delst")},
            domains=dict.fromkeys(("xs", "xd", "pe", "delst"), ("G",)),
        )
    )
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def test_cet_dual_rows_and_base() -> None:
    pm = _build()
    rows = block_residuals(pm, FAMILIES)
    assert set(rows["e_xds"]) == set(rows["e_ps"]) == {(g,) for g in GOODS}
    assert set(rows["e_eds"]) == {("h1",), ("h3",)}
    assert max(abs(r) for cells in rows.values() for r in cells.values()) < 1e-12


def test_cet_dual_infinite() -> None:
    """ω = +Inf: e_xds is ps = γd·pd, e_eds is ps = γe·pe and e_ps is the volume
    balance xs = xd + xe + st, each written as GAMS writes it."""
    pm = _build()
    pm.ps["h3"].value = 1.3
    pm.pd["h3"].value = 0.9
    pm.xe["h3"].value = 4.0
    pm.ps["h4"].value = 2.0
    pm.pd["h4"].value = 2.0
    rows = block_residuals(pm, FAMILIES)
    assert rows["e_xds"][("h3",)] == pytest.approx(1.3 - 1.25 * 0.9, rel=1e-14)
    assert rows["e_eds"][("h3",)] == pytest.approx(1.3 - 1.0 * 1.0, rel=1e-14)
    # xs = 7 + 3 + 1 at the base; xe moved to 4
    assert rows["e_ps"][("h3",)] == pytest.approx((7.0 + 4.0 + 1.0) - 11.0, rel=1e-14)
    assert rows["e_xds"][("h4",)] == pytest.approx(2.0 - 0.8 * 2.0, rel=1e-14)
    assert rows["e_ps"][("h4",)] == pytest.approx(0.0, abs=1e-14)


def test_cet_dual_keeps_the_value_identity_off_the_base() -> None:
    """Finite goods: new destination prices and supply; put ps, xd, xe where
    their rows hold, and ps·(xs - st) = pd·xd + pe·xe must follow."""
    pm = _build()
    for g, (pd, pe, xs) in {"h1": (1.4, 0.7, 60.0), "h2": (0.9, 1.0, 20.0)}.items():
        pm.pd[g].value = pd
        pm.pe[g].set_value(pe, skip_validation=True)
        pm.xs[g].set_value(xs, skip_validation=True)
    # e_ps: "price row == ps"; e_xds / e_eds: "share·... == xd / xe"
    for (g,), r in block_residuals(pm, ("e_ps",))["e_ps"].items():
        if g in ("h1", "h2"):
            pm.ps[g].value = pm.ps[g].value + r
    for fam, var in (("e_xds", pm.xd), ("e_eds", pm.xe)):
        for (g,), r in block_residuals(pm, (fam,))[fam].items():
            if g in ("h1", "h2"):
                var[g].set_value(var[g].value + r, skip_validation=True)
    for g in ("h1", "h2"):
        out = pm.xs[g].value - pm.delst[g].value
        value = pm.pd[g].value * pm.xd[g].value
        value += pm.pe[g].value * (pm.xe[g].value if g == "h1" else 0.0)
        assert pm.ps[g].value * out == pytest.approx(value, rel=1e-12)
