"""MANAGE's border and agent prices of imports and domestic goods (design,
group C). ``ManageBorder`` writes (``data/manage/gams/inc/model.inc``):

- ``e_pma(i)`` (:2499), on ``iImp``: the agents' import price, after tariffs,
  margins and VAT, ``p_chiPMa·pma = (er·pwm·(1+tImp) + pmarg·tmg(i,m))·(1+tVat(i,m))``;
- ``e_pda(i)`` (:2505), on ``iDom``: the agents' domestic price,
  ``p_chiPDa·pda = (p_chiPD·pd + pmarg·tmg(i,d))·(1+tVat(i,d))``;
- ``e_pe(i)`` (:2703), on ``iExp``: the producer price of exports,
  ``p_chiPE·pe·(1+tExp) + pmarg·tmg(i,x) = er·p_chiPWE·pwe``;
- ``e_pwe(i)`` (:2710), on ``iExp``: the world export price, equal to the world
  price when ``p_etaE`` = +Inf (``0 = pwe - γPWE·pweROW``), or on a constant
  elasticity demand curve, ``0 = xe·pwe^η - p_chiE·γPWE^η·pweROW^η`` (c-isr,
  η = 10, in GHA);
- ``e_pwm(i)`` (:2717), on ``iImp``: the world import price, ``0 = pwm - pwmROW``
  (``p_omegaM`` = +Inf for every good in GHA; a finite one raises).

Each row is written as GAMS writes it (``0 = A - B`` as ``B == A``), so its
residual is GAMS's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field, PrivateAttr

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.blocks.base import Block
from equilibria.blocks.trade import AgentPrices, ArmingtonDual, CETDual
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks.make import MAKE_FAMILIES, ManageMake
from equilibria.templates.manage.calibration import Calibration

# every column of MANAGE's 2015 solve is free (gha2015_scalar.gms: FX 0, no bounds)
FREE = -float("inf")
INF = float("inf")

TRADE_FAMILIES: tuple[str, ...] = (
    *MAKE_FAMILIES,
    "e_pma", "e_pda", "e_xat", "e_xdd", "e_xm", "e_pa", "e_paf", "e_xds",
    "e_eds", "e_ps", "e_pe", "e_pwe", "e_pwm",
)  # fmt: skip


class ManageBorder(LevelBlock):
    """Agents' import and domestic prices, and export and world prices."""

    name: str = Field(default="ManageBorder")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["i", "n"]
        self.uses = [
            "er", "pd", "xe", "tImp", "tExp", "tVat", "tmg", "pmarg", "pweROW",
            "pwmROW",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        goods = set_manager.get("i").elements
        ni = len(goods)

        def members(name: str) -> set[str]:
            return {goods[k] for k in np.nonzero(self.value(name))[0]}

        imp, dom, exp_ = members("iImp"), members("iDom"), members("iExp")
        eta = dict(zip(goods, self.value("p_etaE"), strict=True))
        omega_m = dict(zip(goods, self.value("p_omegaM"), strict=True))
        for i in sorted(imp):
            if omega_m[i] != INF:
                raise NotImplementedError(
                    f"ManageBorder: p_omegaM({i}) = {omega_m[i]}; only +Inf is written"
                )

        for name in ("p_chiPMa", "p_chiPDa", "p_chiPD", "p_chiPE", "p_chiPWE"):
            self.param(parameters, name, ("i",))
        self.param(parameters, "p_gammaPWE", ("i",))
        self.param(parameters, "p_chiE", ("i",))
        for name in ("pma", "pda", "pe", "pwe", "pwm"):
            self.var(variables, name, ("i",), (ni,), lower=FREE)

        def pma(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in imp:
                return None
            rhs = (m.er * m.pwm[i] * (1 + m.tImp[i]) + m.pmarg[i] * m.tmg[i, "m"]) * (
                1 + m.tVat[i, "m"]
            )
            return m.p_chiPMa[i] * m.pma[i] == rhs

        def pda(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in dom:
                return None
            rhs = (m.p_chiPD[i] * m.pd[i] + m.pmarg[i] * m.tmg[i, "d"]) * (
                1 + m.tVat[i, "d"]
            )
            return m.p_chiPDa[i] * m.pda[i] == rhs

        def pe(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in exp_:
                return None
            lhs = m.p_chiPE[i] * m.pe[i] * (1 + m.tExp[i]) + m.pmarg[i] * m.tmg[i, "x"]
            return lhs == m.er * m.p_chiPWE[i] * m.pwe[i]

        def pwe(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in exp_:
                return None
            if eta[i] == INF:
                return m.p_gammaPWE[i] * m.pweROW[i] == m.pwe[i]
            e = float(eta[i])
            rhs = m.p_chiE[i] * m.p_gammaPWE[i] ** e * m.pweROW[i] ** e
            return rhs == m.xe[i] * m.pwe[i] ** e

        def pwm(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in imp:
                return None
            return m.pwmROW[i] == m.pwm[i]

        return [
            eq("e_pma", ("i",), pma),
            eq("e_pda", ("i",), pda),
            eq("e_pe", ("i",), pe),
            eq("e_pwe", ("i",), pwe),
            eq("e_pwm", ("i",), pwm),
        ]


class ManageAgentPrices(AgentPrices):
    """``AgentPrices`` plus the emission tax of what the agent burns or uses
    (model.inc:2647): ``sum(em, tEmi·emical·chiEmi·p_rhoEmi·p_phiEmi)``."""

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        if float(self.value("hasEmit")):
            self.required_sets = [*self.required_sets, "em", "emSrc"]
            self.uses = [*self.uses, "tEmi", "emical", "chiEmi"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        self._rates = {}
        if float(self.value("hasEmit")):
            el = [set_manager.get(s).elements for s in ("em", "emSrc", self.agent_set)]
            rate = self.value("p_rhoEmi") * self.value("p_phiEmi")
            rate = rate * (self.value("emiCommFlag") != 0)
            for e, g, a in zip(*np.nonzero(rate), strict=True):
                self._rates.setdefault((el[1][g], el[2][a]), []).append(
                    (el[0][e], float(rate[e, g, a]))
                )
        return super().setup(set_manager, parameters, variables)

    def charge(self, m: Any, good: str, agent: str) -> Any:
        return sum(
            m.tEmi[e, agent] * m.emical * m.chiEmi[e, good, agent] * rate
            for e, rate in self._rates.get((good, agent), ())
        )

    _rates: dict[tuple[str, str], list[tuple[str, float]]] = PrivateAttr(
        default_factory=dict
    )


def trade_group(cal: Calibration) -> tuple[Block, ...]:
    """The blocks of groups B and C, in order, from the calibration."""
    inputs = cal.block_inputs()
    values, start = inputs["values"], inputs["start"]
    return (
        ManageMake(values=values, start=start),
        ArmingtonDual(
            name="ManageArmington",
            values=values,
            start=start,
            good_set="i",
            agent_set="aa",
            total="xat",
            domestic="xd",
            imports="xm",
            price="pa",
            domestic_price="pda",
            import_price="pma",
            demand="xa",
            demand_cells="sam_aa",
            sigma="p_sigmaM",
            ad="p_ad",
            am="p_am",
            gamma_d="p_gammaMd",
            gamma_m="p_gammaMm",
            lower=FREE,
        ),
        CETDual(
            name="ManageCET",
            values=values,
            start=start,
            good_set="i",
            price="ps",
            domestic_price="pd",
            exports="xe",
            total="xs",
            domestic="xd",
            export_price="pe",
            stock_change="delst",
            omega="p_omegaX",
            gd="p_gd",
            ge="p_ge",
            gamma_d="p_gammaXd",
            gamma_e="p_gammaXe",
            lower=FREE,
        ),
        ManageAgentPrices(
            name="ManageAgentPrices",
            values=values,
            start=start,
            good_set="i",
            agent_set="aa",
            agent_price="paf",
            rate="tPaf",
            price="pa",
            cells="sam_aa",
            rate_free="tPaf_free",
            lower=FREE,
        ),
        ManageBorder(values=values, start=start),
    )
