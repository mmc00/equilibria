"""MANAGE's emission tax: its rate, its real value and its revenue.

In the model only with an emission target (``MANAGEData.ghg_target``), as GAMS's
rows exist only with ``hasEmit``. ``ManageEmissionTax`` writes
(``data/manage/gams/inc/model.inc``):

- ``e_tEmi`` (:2611), the tax on emission ``em`` of agent ``aa``: the base rate plus
  the shifters, ``tEmiD0`` (the one a target frees) only on the greenhouse gases;
- ``e_rtEmi`` (:3425), the tax over the GDP price;
- ``e_ygEmi`` (:1765), the revenue from the goods an agent uses, and ``e_ygEmiXP``
  (:1779), from the output of an activity and its use of factors.

The tax enters the prices in the rows of the other blocks: ``e_paf`` (goods,
``border.ManageAgentPrices``), ``e_pxfac_preTax`` (factors) and ``e_pp`` (output).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import declare, factor_use
from equilibria.templates.manage.calibration import (
    EMISSION_TAX_VARIABLES,
    domains_of,
)
from equilibria.templates.manage.data import GHGS

EMISSION_TAX_FAMILIES: tuple[str, ...] = ("e_tEmi", "e_rtEmi", "e_ygEmi", "e_ygEmiXP")


class ManageEmissionTax(LevelBlock):
    """The rate of the emission tax, its real value and its revenue."""

    name: str = Field(default="ManageEmissionTax")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "em", "emSrc", "aa", "a", "i", "actFp", "fpNest", "polltype",
        ]  # fmt: skip
        self.uses = [
            "tEmi", "emical", "chiEmi", "chiEmiFac", "chiEmiXP", "xa", "xfac", "xp",
            "pgdpmp",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        for var in EMISSION_TAX_VARIABLES:
            dom = domains_of(var)
            declare(self, variables, var, dom, tuple(len(el[d]) for d in dom))

        def table(arr: np.ndarray, *domains: str) -> dict[tuple[str, ...], float]:
            return {
                tuple(el[d][k] for d, k in zip(domains, pos, strict=True)): float(
                    arr[pos]
                )
                for pos in zip(*np.nonzero(arr), strict=True)
            }

        value = self.value
        emitters = set(table(value("emiFlag"), "em", "aa"))
        free = set(table(value("tEmi_free"), "em", "aa"))
        criteria = {e for (e,) in table(value("ema"), "em")}
        ghg = value("p_emiConv")[:, el["polltype"].index(GHGS)]
        greenhouse = {e for e, w in zip(el["em"], ghg, strict=True) if w != 0}
        used = table(value("p_rhoEmi") * value("p_phiEmi"), "em", "emSrc", "aa")
        made = table(value("p_rhoEmiXP") * value("p_phiEmiXP"), "em", "a")
        factor = table(value("p_rhoEmiFac") * value("p_phiEmiFac"), "em", "actFp", "a")
        flag = set(table(value("flagXfac"), "fpNest", "a"))

        def rate(m: Any, idx: tuple[str, ...]) -> Any:
            e, aa = idx
            if idx not in emitters or idx not in free:
                return None
            added = m.tEmi0[e, aa] + m.tEmiD1[e] + m.tEmiD2[aa]
            if e in greenhouse:
                added = added + m.tEmiD0
            return m.tEmi[e, aa] == added * m.tEmiM0 * m.tEmiM1[e] * m.tEmiM2[aa]

        def real_rate(m: Any, idx: tuple[str, ...]) -> Any:
            e, aa = idx
            if idx not in emitters or idx not in free or e in criteria:
                return None
            return m.rtEmi[e, aa] * m.pgdpmp == m.tEmi[e, aa]

        use = factor_use(self)

        def from_goods(m: Any, idx: tuple[str, ...]) -> Any:
            (aa,) = idx
            return m.ygEmi[aa] == sum(
                m.tEmi[e, aa] * m.emical * m.chiEmi[e, s, aa] * w * m.xa[s, aa]
                for (e, s, a), w in used.items()
                if a == aa and (e, a) in emitters
            )

        def from_activity(m: Any, idx: tuple[str, ...]) -> Any:
            (a,) = idx
            return m.ygEmiXP[a] == sum(
                m.tEmi[e, a] * m.emical * m.chiEmiXP[e, a] * w * m.xp[a]
                for (e, b), w in made.items()
                if b == a and (e, a) in emitters
            ) + sum(
                m.tEmi[e, a] * m.emical * m.chiEmiFac[e, f, a] * w * use(m, f, a)
                for (e, f, b), w in factor.items()
                if b == a and (f, a) in flag
            )

        return [
            eq("e_tEmi", ("em", "aa"), rate),
            eq("e_rtEmi", ("em", "aa"), real_rate),
            eq("e_ygEmi", ("aa",), from_goods),
            eq("e_ygEmiXP", ("a",), from_activity),
        ]
