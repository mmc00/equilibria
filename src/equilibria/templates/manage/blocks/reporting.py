"""MANAGE's reporting identities (design, group M).

``ManageReporting`` writes (``data/manage/gams/inc/model.inc``):

- ``e_rgdppc`` (:3278), real GDP per capita, and ``e_ggdppc`` (:3283), its
  growth over last year's level (``rgdppc.l(t-1)``: the lag ``rgdppc_lag``);
- ``e_gdpfc`` (:3288), nominal GDP at factor cost (``pxfac·xfac`` over the
  factors of each activity, ``flagXFac(actFp, a)``), ``e_rgdpfc`` (:3294) at the
  base prices ``pxfac.l(t0)`` and ``e_pgdpfc`` (:3299) their ratio;
- ``e_rshrGDP`` (:3304), every final demander's share of real GDP;
  ``e_nshrGDP`` (:3309), the nominal shares of the demanders with ``p_yf0``;
- ``e_GdpCompShr`` (:3349) over ``nipa`` with a demander (``mapn``), with
  ``e_GdpCompShrX`` (:3354) and ``e_GdpCompShrM`` (:3359), exports and minus
  imports, all over real GDP;
- ``e_SectTot`` (:3589), value added at pre-tax factor prices, and
  ``e_SectShr`` (:3594), each aggregate sector's share of it (``mapAagr``);
- ``e_dummy`` (:3609), ``dummy = 0`` (the objective of the CNS).

Every row defines a variable no core row reads (role R). ``rshrGDP`` and
``nshrGDP`` are declared here; ManageMacro's ``e_rshrGDPGov`` reads only their
free masks, as a condition.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import (
    declare,
    declare_lag,
    factor_use,
)

REPORT_FAMILIES: tuple[str, ...] = (
    "e_rgdppc", "e_ggdppc", "e_gdpfc", "e_rgdpfc", "e_pgdpfc", "e_rshrGDP",
    "e_nshrGDP", "e_GdpCompShr", "e_GdpCompShrX", "e_GdpCompShrM", "e_SectTot",
    "e_SectShr", "e_dummy",
)  # fmt: skip

# GAMS's domains of the variables ManageReporting declares (model.inc:531-540,
# 684-686)
REPORT_VARIABLES: dict[str, tuple[str, ...]] = {
    "rgdppc": (), "ggdppc": (), "gdpfc": (), "rgdpfc": (), "pgdpfc": (),
    "rshrGDP": ("oa",), "nshrGDP": ("oa",), "GdpCompShr": ("nipa",),
    "SectTot": (), "SectShr": ("aagr",), "dummy": (),
}  # fmt: skip

# the labels GAMS names in the rows (model.inc:3279, 3354, 3359)
TOTAL, EXPORTS, IMPORTS = "ptotl", "expo", "impo"


def _label(elements: tuple[str, ...], name: str) -> str:
    (out,) = [e for e in elements if e.lower() == name.lower()]
    return out


class ManageReporting(LevelBlock):
    """GDP per capita and at factor cost, GDP shares, sector shares."""

    name: str = Field(default="ManageReporting")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["oa", "nipa", "aagr", "a", "fpNest", "actFp", "cohorts"]
        self.uses = [
            "pop", "rgdpmp", "pxfac", "xfac", "xfd", "yf", "gdpmp", "rTotExp",
            "rtotimp", "pxfac_preTax",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        for var, dom in REPORT_VARIABLES.items():
            declare(self, variables, var, dom, tuple(len(el[d]) for d in dom))
        declare_lag(self, variables, "rgdppc", (), ())

        def members(name: str, *domains: str) -> list[tuple[str, ...]]:
            arr = self.value(name)
            return [
                tuple(el[d][k] for d, k in zip(domains, pos, strict=True))
                for pos in zip(*np.nonzero(arr), strict=True)
            ]

        factors = set(el["actFp"])
        # flagXFac(actFp, a): the factors each activity uses (one vintage)
        uses = [(n, a) for n, a in members("flagXfac", "fpNest", "a") if n in factors]
        pxfac_t0 = self.value("pxfac_t0")
        nodes = {n: k for k, n in enumerate(el["fpNest"])}
        acts = {a: k for k, a in enumerate(el["a"])}
        base_price = {(n, a): float(pxfac_t0[nodes[n], acts[a]]) for n, a in uses}
        demanders = {f for (f,) in members("p_yf0", "oa")}
        components: dict[str, list[str]] = {}
        for f, n in members("mapn", "oa", "nipa"):
            components.setdefault(n, []).append(f)
        sector: dict[str, list[str]] = {}
        for g, a in members("mapAagr", "aagr", "a"):
            sector.setdefault(g, []).append(a)
        total = _label(el["cohorts"], TOTAL)
        exports, imports = _label(el["nipa"], EXPORTS), _label(el["nipa"], IMPORTS)

        def row(lhs: Any, rhs: Any) -> Any:
            return lhs - rhs == 0

        use = factor_use(self)

        def value_added(m: Any, acts_: set[str] | None = None) -> Any:
            return sum(
                m.pxfac_preTax[n, a] * use(m, n, a)
                for n, a in uses
                if acts_ is None or a in acts_
            )

        def rgdppc(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.rgdppc * m.pop[total], m.rgdpmp)

        def ggdppc(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.rgdppc, m.rgdppc_lag * (1 + m.ggdppc))

        def gdpfc(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.gdpfc, sum(m.pxfac[n, a] * use(m, n, a) for n, a in uses))

        def rgdpfc(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.rgdpfc, sum(base_price[c] * use(m, *c) for c in uses))

        def pgdpfc(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.pgdpfc, m.gdpfc / m.rgdpfc)

        def rshr_gdp(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx
            return row(m.rshrGDP[f], m.xfd[f] / m.rgdpmp)

        def nshr_gdp(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx
            if f not in demanders:
                return None
            return row(m.nshrGDP[f], m.yf[f] / m.gdpmp)

        def gdp_comp_shr(m: Any, idx: tuple[str, ...]) -> Any:
            (n,) = idx
            if n not in components:
                return None
            return row(m.GdpCompShr[n], sum(m.xfd[f] for f in components[n]) / m.rgdpmp)

        def gdp_comp_shr_x(m: Any, idx: tuple[str, ...]) -> Any:
            (n,) = idx
            if n != exports:
                return None
            return row(m.GdpCompShr[n], m.rTotExp / m.rgdpmp)

        def gdp_comp_shr_m(m: Any, idx: tuple[str, ...]) -> Any:
            (n,) = idx
            if n != imports:
                return None
            return row(m.GdpCompShr[n], -m.rtotimp / m.rgdpmp)

        def sect_tot(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.SectTot, value_added(m))

        def sect_shr(m: Any, idx: tuple[str, ...]) -> Any:
            (g,) = idx
            if g not in sector:
                return None
            return row(m.SectShr[g], value_added(m, set(sector[g])) / m.SectTot)

        def dummy(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.dummy, 0)

        return [
            eq("e_rgdppc", (), rgdppc),
            eq("e_ggdppc", (), ggdppc),
            eq("e_gdpfc", (), gdpfc),
            eq("e_rgdpfc", (), rgdpfc),
            eq("e_pgdpfc", (), pgdpfc),
            eq("e_rshrGDP", ("oa",), rshr_gdp),
            eq("e_nshrGDP", ("oa",), nshr_gdp),
            eq("e_GdpCompShr", ("nipa",), gdp_comp_shr),
            eq("e_GdpCompShrX", ("nipa",), gdp_comp_shr_x),
            eq("e_GdpCompShrM", ("nipa",), gdp_comp_shr_m),
            eq("e_SectTot", (), sect_tot),
            eq("e_SectShr", ("aagr",), sect_shr),
            eq("e_dummy", (), dummy),
        ]
