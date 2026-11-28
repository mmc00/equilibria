"""MANAGE's final demand group (design, group D): households, government and
investment.

Three blocks write it (``data/manage/gams/inc/model.inc``):

- the demand tree, a second ``CESTree`` (``demand_tree``): the bundles
  ``xak(oa,kNest)`` below the top level and the goods ``xa(i,oa)`` priced at
  ``p_chiPA·paf``, ``e_xak`` (:2303), ``e_pxak`` (:2315), ``e_xaoa`` (:2335);
- the household CDE over the top bundles (``CDEDemand``: ``e_cdeInt`` ...
  ``e_xakShr``, :2216-2257);
- ``ManageFinalDemand``: the other final demanders' top bundles and price
  (``e_xakf`` :2284, ``e_pf`` :2294), the household price index (``e_pfh``,
  :2261) and the value of final demand (``e_yf``, :2435).

``xa`` is declared by ``ManageProduction`` and ``paf`` by ``AgentPrices``; the
total demand ``xfd`` and population ``hpop`` by later groups. GAMS's damage
factor ``m_dmgAgg`` is 1 (``ifDmg = 0``) and ``(1 + lambdaNRG) $ e(i)`` is 1
(``lambdaNRG`` fixed at 0): neither is written (``calibration``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.blocks.base import Block
from equilibria.blocks.demand import CDEDemand
from equilibria.blocks.production import CESTree
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks.production import FREE
from equilibria.templates.manage.calibration import Calibration

FINAL_DEMAND_FAMILIES: tuple[str, ...] = (
    "e_cdeInt", "e_consScale", "e_xakh", "e_uh", "e_mmuh", "e_xakShr",
    "e_pfh", "e_xakf", "e_pf", "e_xak", "e_pxak", "e_xaoa", "e_yf",
)  # fmt: skip


def demand_tree(values: dict[str, Any], start: dict[str, Any]) -> CESTree:
    """The demand nests: ``p_afk(oa, kNest, kNest1)`` between bundles,
    ``p_af(oa, i, kNest)`` from goods, owner first as GAMS indexes them."""
    return CESTree(
        name="DemandTree",
        values=values,
        start=start,
        quantity="xak",
        price="pxak",
        leaf_shifter="lambdaOa",
        node_set="kNest",
        owner_set="oa",
        owner_first=True,
        alpha="p_afk",
        sigma="p_sigmaC",
        leaf_set="i",
        leaf_alpha="p_af",
        leaf_quantity="xa",
        leaf_price="paf",
        leaf_coef="p_chiPA",
        lower=FREE,
    )


def household_demand(values: dict[str, Any], start: dict[str, Any]) -> CDEDemand:
    """The CDE over the top bundles of ``akFact`` (households), and the budget
    shares of every final demander."""
    return CDEDemand(
        name="HouseholdDemand",
        values=values,
        start=start,
        owner_set="oa",
        household_set="h",
        bundle_set="kNest",
        cells="akFact",
        lower=FREE,
    )


class ManageFinalDemand(LevelBlock):
    """The top bundles and prices of the non-household final demanders, the
    household price index and the value of final demand."""

    name: str = Field(default="ManageFinalDemand")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["oa", "f", "h", "kNest", "i"]
        self.uses = ["xak", "pxak", "xfd", "xa", "paf"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}

        def members(name: str, *sets: str) -> set[tuple[str, ...]]:
            arr = self.value(name)
            return {
                tuple(el[s][i] for s, i in zip(sets, pos, strict=True))
                for pos in zip(*np.nonzero(arr), strict=True)
            }

        top = {k for (k,) in members("topKNest", "kNest")}
        akf = members("p_akf", "oa", "kNest")
        sigma_f = dict(zip(el["f"], self.value("p_sigmaF"), strict=True))
        yf0 = {o for (o,) in members("p_yf0", "oa")}
        sam_h = members("sam_h", "i", "h")

        self.param(parameters, "p_akf", ("oa", "kNest"))
        self.param(parameters, "p_sigmaF", ("f",))
        self.param(parameters, "p_pafini", ("i", "h"))
        self.var(variables, "pf", ("oa",), (len(el["oa"]),), lower=FREE)
        self.var(variables, "yf", ("oa",), (len(el["oa"]),), lower=FREE)

        def bundles(f: str) -> list[str]:
            return [k for k in el["kNest"] if k in top and (f, k) in akf]

        def xakf(m: Any, idx: tuple[str, ...]) -> Any:
            f, k = idx  # e_xakf(f,topKNest) $ p_akf
            if k not in top or (f, k) not in akf:
                return None
            rhs = m.p_akf[f, k] * m.xfd[f]
            if sigma_f[f] != 0:
                rhs = rhs * (m.pf[f] / m.pxak[f, k]) ** m.p_sigmaF[f]
            return m.xak[f, k] == rhs

        def pf(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx  # e_pf(f) $ p_yf0
            if f not in yf0:
                return None
            ks = bundles(f)
            if sigma_f[f] != 0:
                power = 1 - m.p_sigmaF[f]
                rhs = sum(m.p_akf[f, k] * m.pxak[f, k] ** power for k in ks) ** (
                    1 / power
                )
            else:
                rhs = sum(m.p_akf[f, k] * m.pxak[f, k] for k in ks)
            return m.pf[f] == rhs

        def pfh(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx  # Paasche index over the goods of sam(i,h)
            goods = [i for i in el["i"] if (i, h) in sam_h]
            spent = sum(m.xa[i, h] * m.paf[i, h] for i in goods)
            at_base = sum(m.xa[i, h] * m.p_pafini[i, h] for i in goods)
            return m.pf[h] == spent / at_base

        def yf(m: Any, idx: tuple[str, ...]) -> Any:
            (o,) = idx  # e_yf(oa) $ p_yf0
            if o not in yf0:
                return None
            return m.yf[o] == m.pf[o] * m.xfd[o]

        return [
            eq("e_xakf", ("f", "kNest"), xakf),
            eq("e_pf", ("f",), pf),
            eq("e_pfh", ("h",), pfh),
            eq("e_yf", ("oa",), yf),
        ]


def final_demand_group(cal: Calibration) -> tuple[Block, ...]:
    """The blocks of group D, in order, from the calibration."""
    inputs = cal.block_inputs()
    values, start = inputs["values"], inputs["start"]
    return (
        demand_tree(values, start),
        household_demand(values, start),
        ManageFinalDemand(values=values, start=start),
    )
