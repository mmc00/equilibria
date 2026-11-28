"""A two-source Armington CES in share and dual-price form.

The rows are MANAGE-WB's (``data/manage/gams/inc/model.inc:2512-2539``), over the
goods of ``good_set``:

- ``total_row`` (``e_xat``, :2512): the total is the sum of the agents'
  demands, over the (good, agent) cells of ``demand_cells``;
- ``domestic_row`` (``e_xdd``, :2519), for every good with a domestic share:
  ``xd = ad·γd^(σ-1)·xat·(pa/pda)^σ``;
- ``import_row`` (``e_xm``, :2527), for every good with an import share:
  ``xm = am·γm^(σ-1)·xat·(pa/pma)^σ``;
- ``price_row`` (``e_pa``, :2535), for every good with a share: the dual price
  ``pa = (ad·(pda/γd)^(1-σ) + am·(pma/γm)^(1-σ))^(1/(1-σ))``, a term per source
  the good has.

A good may lack either source (a share of 0): it has no row for that source and
its price row has one term. ``γd``, ``γm`` are efficiency shifters. Each row is
written as GAMS writes it (``lhs = rhs``), so its residual is GAMS's. MANAGE's
additive (volume preserving) branch (``addCest``) is not written; σ = 1 (which
the dual price cannot take) raises.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LEVEL_FLOOR, LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation


class ArmingtonDual(LevelBlock):
    """Total, domestic and import demand and the composite price of each good."""

    name: str = Field(default="ArmingtonDual")
    good_set: str
    agent_set: str
    # names of the variables it declares
    total: str
    domestic: str
    imports: str
    price: str
    # names of the variables it reads
    domestic_price: str
    import_price: str
    demand: str  # the agents' demand (good, agent), summed into the total
    # names of the parameters (over the goods; demand_cells over (good, agent))
    demand_cells: str
    sigma: str
    ad: str
    am: str
    gamma_d: str
    gamma_m: str
    # the equation families (MANAGE's names)
    total_row: str = "e_xat"
    domestic_row: str = "e_xdd"
    import_row: str = "e_xm"
    price_row: str = "e_pa"
    lower: float = LEVEL_FLOOR

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [self.good_set, self.agent_set]
        self.uses = [self.domestic_price, self.import_price, self.demand]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        goods = set_manager.get(self.good_set).elements
        agents = set_manager.get(self.agent_set).elements
        ng = len(goods)
        ad, am = self.value(self.ad), self.value(self.am)
        sigma = self.value(self.sigma)
        cells = self.value(self.demand_cells)
        if cells.shape != (ng, len(agents)):
            raise ValueError(
                f"ArmingtonDual {self.name}: {self.demand_cells} is {cells.shape}, "
                f"the sets give {(ng, len(agents))}"
            )
        has_d = {g: bool(ad[k]) for k, g in enumerate(goods)}
        has_m = {g: bool(am[k]) for k, g in enumerate(goods)}
        sig = {g: float(sigma[k]) for k, g in enumerate(goods)}
        for g in goods:
            if (has_d[g] or has_m[g]) and (sig[g] == 1 or not np.isfinite(sig[g])):
                raise NotImplementedError(
                    f"ArmingtonDual {self.name}: {self.sigma}({g}) = {sig[g]}; "
                    "only a finite elasticity other than 1 is written"
                )
        buyers = {
            g: [agents[j] for j in np.nonzero(cells[k])[0]] for k, g in enumerate(goods)
        }

        for name in (self.ad, self.am, self.gamma_d, self.gamma_m):
            self.param(parameters, name, (self.good_set,))
        for name in (self.total, self.domestic, self.imports, self.price):
            self.var(variables, name, (self.good_set,), (ng,), lower=self.lower)

        def total(m: Any, idx: tuple[str, ...]) -> Any:
            (g,) = idx
            if not (has_d[g] or has_m[g]):
                return None
            q = getattr(m, self.demand)
            return getattr(m, self.total)[g] == sum(q[g, a] for a in buyers[g])

        def source(
            share: str, gamma: str, qty: str, price: str, has: dict[str, bool]
        ) -> Any:
            def rule(m: Any, idx: tuple[str, ...]) -> Any:
                (g,) = idx
                if not has[g]:
                    return None
                s = sig[g]
                pa = getattr(m, self.price)[g]
                rhs = (
                    getattr(m, share)[g] * getattr(m, gamma)[g] ** (s - 1)
                    * getattr(m, self.total)[g]
                    * (pa / getattr(m, price)[g]) ** s
                )  # fmt: skip
                return getattr(m, qty)[g] == rhs

            return rule

        def price(m: Any, idx: tuple[str, ...]) -> Any:
            (g,) = idx
            if not (has_d[g] or has_m[g]):
                return None
            power = 1 - sig[g]
            terms = []
            for has, share, p, gamma in (
                (has_d, self.ad, self.domestic_price, self.gamma_d),
                (has_m, self.am, self.import_price, self.gamma_m),
            ):
                if has[g]:
                    ratio = getattr(m, p)[g] / getattr(m, gamma)[g]
                    terms.append(getattr(m, share)[g] * ratio**power)
            return getattr(m, self.price)[g] == sum(terms) ** (1 / power)

        dom = (self.good_set,)
        return [
            eq(self.total_row, dom, total),
            eq(
                self.domestic_row,
                dom,
                source(
                    self.ad, self.gamma_d, self.domestic, self.domestic_price, has_d
                ),
            ),
            eq(
                self.import_row,
                dom,
                source(self.am, self.gamma_m, self.imports, self.import_price, has_m),
            ),
            eq(self.price_row, dom, price),
        ]
