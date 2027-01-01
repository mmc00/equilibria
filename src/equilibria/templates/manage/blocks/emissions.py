"""MANAGE's emissions, energy intensity and land cover (design, group L).

``ManageEmissions`` writes (``data/manage/gams/inc/model.inc``):

- ``e_emiComm`` (:3375), emissions from the use of a good, over
  ``emiCommFlag``: ``emical·chiEmi·p_rhoEmi·xa``; ``e_emiFact`` (:3381), from
  the use of a factor where ``p_rhoEmiFac`` is not 0; ``e_emiProd`` (:3387),
  from the volume of output where ``p_rhoEmiXP`` is not 0 (it defines
  ``emiXP``);
- ``e_emiSecA`` (:3398), the emissions of each agent of ``emiFlag``, their sum;
  ``e_emiTot`` (:3430) by emission, ``e_emiGHG`` (:3494) by pollution type
  (``p_emiConv``) and ``e_emiInt`` (:3499) per unit of real GDP;
- ``e_emiInv`` (:3409), the inventories: the emissions shared out by
  ``p_ghgInvAlloc`` (its third index a good, a factor or "EmiXP":
  ``calibration._inventory_shares``);
- ``e_lCovArea`` (:3447), the land cover of each AEZ: last year's plus the
  change of the managed land (crop land with the land use of ``crops``,
  pasture with ``anim``, forest with ``frs``) and, for the unmanaged land, less
  the change of its drivers times ``lndTransMat``; ``e_builtUpArea`` (:3486),
  built-up land, driven by GDP per capita and population; ``e_dCarbon``
  (:3438), the carbon stock change, ``carbCnt`` times the change of cover;
- ``e_nrgInt`` (:3599) and ``e_elyInt`` (:3604), energy and electricity per
  unit of real GDP.

Every row defines a variable no core row reads (role R). The land rows read
last year's levels (``xfac.l(t-1)``, ``lCovArea.l(t-1)``: the lags
``<var>_lag``) and the base (``lCovArea.l(t0)``, ``pop.l(t0)``: ``<var>_t0``);
``tNext`` holds no year before the solve year (``calibration`` checks it), so
the ``.l`` branch of each lag is the one written. What the block leaves out
(land-use emissions, the real emission tax, the carbon terms of e_emiInv and
e_emiTot, exogenous land cover change) ``calibration`` refuses unless it is off
in the data.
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

EMISSION_FAMILIES: tuple[str, ...] = (
    "e_emiComm", "e_emiFact", "e_emiProd", "e_emiSecA", "e_emiTot", "e_emiGHG",
    "e_emiInv", "e_emiInt", "e_dCarbon", "e_lCovArea", "e_builtUpArea",
    "e_nrgInt", "e_elyInt",
)  # fmt: skip

# the domains of the variables ManageEmissions declares (calibration.VARIABLES:
# GAMS's, emiComm and emiFact narrowed to the cells that exist)
EMISSION_VARIABLES: dict[str, tuple[str, ...]] = {
    "emiComm": ("em", "emSrc", "aa"), "chiEmi": ("em", "emSrc", "aa"),
    "emiFact": ("em", "actFp", "a"), "chiEmiFac": ("em", "actFp", "a"),
    "emiXP": ("em", "a"), "emiSecA": ("em", "aa"), "emiTot": ("em",),
    "emiGHG": ("polltype",), "emiInv": ("ghgInv", "em"), "emiInt": ("polltype",),
    "dCarbon": ("fpNest", "lCov"), "lCovArea": ("fpNest", "lCov"),
    "nrgInt": (), "elyInt": (),
}  # fmt: skip

EMISSION_LAGS: dict[str, tuple[str, ...]] = {
    "xfac": ("fpNest", "a"), "lCovArea": ("fpNest", "lCov"),
}  # fmt: skip

# GAMS names these land covers and the total population in the rows
# (model.inc:3460-3488); labels are case-insensitive
CROP, PASTURE, FOREST, BUILT_UP = "cropLand", "pastureLand", "forest", "builtupLand"
TOTAL = "ptotl"
# e_builtUpArea's elasticities (model.inc:3490-3491)
INCOME_ELASTICITY, DENSITY_ELASTICITY = 0.33503, 0.17634
# the CO2 equivalent of a carbon stock change (model.inc:3418, 3433) is in the
# terms calibration refuses; e_dCarbon reads no factor


def _label(elements: tuple[str, ...], name: str) -> str:
    (out,) = [e for e in elements if e.lower() == name.lower()]
    return out


class ManageEmissions(LevelBlock):
    """Emissions by source, agent, type and inventory; land cover; intensities."""

    name: str = Field(default="ManageEmissions")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "em", "emSrc", "aa", "a", "i", "actFp", "fpNest", "lCov", "polltype",
            "ghgInv", "cohorts",
        ]  # fmt: skip
        self.uses = ["xa", "xfac", "xp", "emical", "chiEmiXP", "xat", "rgdpmp", "pop"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        for var, dom in EMISSION_VARIABLES.items():
            declare(self, variables, var, dom, tuple(len(el[d]) for d in dom))
        lags = dict(EMISSION_LAGS)
        if float(self.value("ifVint")):
            lags["xfacNew"] = lags["xfac"]
        for var, dom in lags.items():
            declare_lag(self, variables, var, dom, tuple(len(el[d]) for d in dom))

        def members(name: str, *domains: str) -> list[tuple[str, ...]]:
            arr = self.value(name)
            return [
                tuple(el[d][k] for d, k in zip(domains, pos, strict=True))
                for pos in zip(*np.nonzero(arr), strict=True)
            ]

        def table(name: str, *domains: str) -> dict[tuple[str, ...], float]:
            arr = self.value(name)
            return {
                tuple(el[d][k] for d, k in zip(domains, pos, strict=True)): float(
                    arr[pos]
                )
                for pos in zip(*np.nonzero(arr), strict=True)
            }

        def one(name: str, domain: str) -> list[str]:
            return [k for (k,) in members(name, domain)]

        emitters = set(members("emiFlag", "em", "aa"))
        sources = members("emiCommFlag", "em", "emSrc", "aa")
        rho = table("p_rhoEmi", "em", "emSrc", "aa")
        rho_fac = table("p_rhoEmiFac", "em", "actFp", "a")
        rho_xp = table("p_rhoEmiXP", "em", "a")
        conv = table("p_emiConv", "em", "polltype")
        shares = {
            "comm": table("p_ghgInvAlloc_comm", "ghgInv", "em", "emSrc", "aa"),
            "fact": table("p_ghgInvAlloc_fact", "ghgInv", "em", "actFp", "a"),
            "xp": table("p_ghgInvAlloc_xp", "ghgInv", "em", "a"),
        }
        flag = {(n, a) for n, a in members("flagXfac", "fpNest", "a")}
        acts = set(el["a"])
        land = set(one("actHa", "fpNest"))
        managed, unmanaged = set(one("lCovMng", "lCov")), set(one("lCovUnMng", "lCov"))
        drivers = one("lCovDrv", "lCov")
        uses = {
            _label(el["lCov"], CROP): one("crops", "a"),
            _label(el["lCov"], PASTURE): one("anim", "a"),
            _label(el["lCov"], FOREST): one("frs", "a"),
        }
        built_up = _label(el["lCov"], BUILT_UP)
        carbon = table("carbCnt", "fpNest", "lCov")
        transition = table("lndTransMat", "fpNest", "lCov", "lCov")
        cover_t0 = dict(
            zip(
                [(n, c) for n in el["fpNest"] for c in el["lCov"]],
                self.value("lCovArea_t0").reshape(-1),
                strict=True,
            )
        )
        total = _label(el["cohorts"], TOTAL)
        pop_t0 = float(self.value("pop_t0")[el["cohorts"].index(total)])
        rgdpmp_t0 = float(self.value("rgdpmp_t0"))
        energy, electricity = one("e", "i"), one("iElec", "i")
        any_emitter = bool(emitters)

        def row(lhs: Any, rhs: Any) -> Any:
            return lhs - rhs == 0

        set_sources = set(sources)

        used, used_last = factor_use(self), factor_use(self, "_lag")

        def emi_comm(m: Any, idx: tuple[str, ...]) -> Any:
            e, s, aa = idx
            if idx not in set_sources:
                return None
            rate = rho.get(idx, 0.0)
            rhs = m.emical * m.chiEmi[e, s, aa] * rate * m.xa[s, aa]
            return row(m.emiComm[e, s, aa], rhs)

        def emi_fact(m: Any, idx: tuple[str, ...]) -> Any:
            e, f, a = idx
            if (e, f, a) not in rho_fac:
                return None
            use = used(m, f, a) if (f, a) in flag else 0.0
            rhs = m.emical * m.chiEmiFac[e, f, a] * rho_fac[(e, f, a)] * use
            return row(m.emiFact[e, f, a], rhs)

        def emi_prod(m: Any, idx: tuple[str, ...]) -> Any:
            e, a = idx
            if (e, a) not in rho_xp:
                return None
            rhs = m.emical * m.chiEmiXP[e, a] * rho_xp[(e, a)] * m.xp[a]
            return row(m.emiXP[e, a], rhs)

        def emi_seca(m: Any, idx: tuple[str, ...]) -> Any:
            e, aa = idx
            if idx not in emitters:
                return None
            total_ = sum(m.emiComm[g, s, a] for g, s, a in sources if (g, a) == idx)
            if aa in acts:
                total_ += sum(
                    m.emiFact[g, f, a] for g, f, a in rho_fac if (g, a) == idx
                )
                if (e, aa) in rho_xp:
                    total_ += m.emiXP[e, aa]
            return row(m.emiSecA[e, aa], total_)

        def emi_tot(m: Any, idx: tuple[str, ...]) -> Any:
            (e,) = idx
            if not any_emitter:
                return None
            return row(m.emiTot[e], sum(m.emiSecA[g, a] for g, a in emitters if g == e))

        def emi_ghg(m: Any, idx: tuple[str, ...]) -> Any:
            (p,) = idx
            if not any_emitter:
                return None
            weighted = sum(w * m.emiTot[e] for (e, q), w in conv.items() if q == p)
            return row(m.emiGHG[p], weighted)

        def emi_inv(m: Any, idx: tuple[str, ...]) -> Any:
            g, e = idx
            if not any_emitter:
                return None
            total_ = sum(
                w * m.emiComm[e2, s, aa]
                for (g2, e2, s, aa), w in shares["comm"].items()
                if (g2, e2) == idx and (e2, s, aa) in set_sources
            )
            total_ += sum(
                w * m.emiFact[e2, f, a]
                for (g2, e2, f, a), w in shares["fact"].items()
                if (g2, e2) == idx
            )
            total_ += sum(
                w * m.emiXP[e2, a]
                for (g2, e2, a), w in shares["xp"].items()
                if (g2, e2) == idx and (e2, a) in rho_xp
            )
            return row(m.emiInv[g, e], total_)

        def emi_int(m: Any, idx: tuple[str, ...]) -> Any:
            (p,) = idx
            if not any_emitter:
                return None
            return row(m.emiInt[p], m.emiGHG[p] / m.rgdpmp)

        def change(m: Any, n: str, c: str) -> Any:
            return m.lCovArea[n, c] - m.lCovArea_lag[n, c]

        def d_carbon(m: Any, idx: tuple[str, ...]) -> Any:
            n, c = idx
            if n not in land or cover_t0[n, c] <= 0 or idx not in carbon:
                return None
            return row(m.dCarbon[n, c], carbon[idx] * change(m, n, c))

        def l_cov_area(m: Any, idx: tuple[str, ...]) -> Any:
            n, c = idx
            if n not in land or cover_t0[n, c] <= 0:
                return None
            if c not in managed and c not in unmanaged:
                return None
            rhs = m.lCovArea_lag[n, c]
            rhs += sum(
                used(m, n, a) - used_last(m, n, a)
                for a in uses.get(c, ())
                if (n, a) in flag
            )
            if c in unmanaged:
                rhs -= sum(
                    change(m, n, d) * transition.get((n, d, c), 0.0)
                    for d in drivers
                    if cover_t0[(n, d)] > 0
                )
            return row(m.lCovArea[n, c], rhs)

        def built_up_area(m: Any, idx: tuple[str, ...]) -> Any:
            n, c = idx
            if c != built_up or n not in land or cover_t0[n, c] <= 0:
                return None
            pop = m.pop[total]
            income = (m.rgdpmp / rgdpmp_t0 * pop_t0 / pop) ** INCOME_ELASTICITY
            density = (pop / pop_t0) ** (1 - DENSITY_ELASTICITY)
            return row(m.lCovArea[n, c] / cover_t0[n, c], income * density)

        def nrg_int(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.nrgInt, sum(m.xat[i] for i in energy) / m.rgdpmp)

        def ely_int(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.elyInt, sum(m.xat[i] for i in electricity) / m.rgdpmp)

        return [
            eq("e_emiComm", ("em", "emSrc", "aa"), emi_comm),
            eq("e_emiFact", ("em", "actFp", "a"), emi_fact),
            eq("e_emiProd", ("em", "a"), emi_prod),
            eq("e_emiSecA", ("em", "aa"), emi_seca),
            eq("e_emiTot", ("em",), emi_tot),
            eq("e_emiGHG", ("polltype",), emi_ghg),
            eq("e_emiInv", ("ghgInv", "em"), emi_inv),
            eq("e_emiInt", ("polltype",), emi_int),
            eq("e_dCarbon", ("fpNest", "lCov"), d_carbon),
            eq("e_lCovArea", ("fpNest", "lCov"), l_cov_area),
            eq("e_builtUpArea", ("fpNest", "lCov"), built_up_area),
            eq("e_nrgInt", (), nrg_int),
            eq("e_elyInt", (), ely_int),
        ]
