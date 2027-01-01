"""MANAGE's government (design, group F): tax rates, revenues and balances.

``ManageGovernment`` writes (``data/manage/gams/inc/model.inc``):

- the rate rows ``e_tPit`` (:2618), ``e_tCIT`` (:2624), ``e_tVat`` (:2630) and
  ``e_tPaf`` (:2636): ``rate = (base + additive shifters) · multiplicative
  shifters · (sign(rate.l(t-1))·(tmAll - 1) + 1)``. ``e_tVat`` and ``e_tPaf``
  exist only where the rate is free (``.range ne 0``): the 7 goods Ghana does
  not produce (21 and 31 rows); every other cell is fixed, and fixing these too
  would drop 52 rows (plan, Review Focus 4). The sign reads last year's rate,
  ``<rate>_lag``.
- ``e_ygPit`` (:1792), ``e_ygCit`` (:1802), ``e_ygPaf`` (:1751): revenue by
  household, enterprise and good;
- the 16 revenue streams ``yg(g)``, one family per stream as in GAMS
  (``e_ygTotFacNatres`` ... ``e_ygTotPaf``, :1690-1807), all onto the one
  variable ``yg`` (``model_def.inc:81-96``). The emission streams are 0
  (``hasEmiT = 0``, checked by ``calibration``);
- ``e_ygTot`` (:1827), ``e_ygov`` (:1812), ``e_gtax`` (:1832), ``e_govTr``
  (:1838; the fiscal rule is off, ``ifFiscalResp = 0``), and the balances
  ``e_primaryBalance`` (:1844), ``e_fiscalBalance`` (:1866), ``e_govBalance``
  (:1873), ``e_rgovBalance`` (:1879).

The rates the revenue rows read are declared here, fixed where GAMS fixes them:
``tVat``, ``tImp``, ``tExp`` (held fixed by the trade tests until now), the
factor and production rates ``tFac``, ``tPrd``, ``tpsb``, ``tPhn``, and the
income tax rates. ``tPaf`` is ``AgentPrices``' (group C); its rate row is here.
GHA writes no rate row for ``tImp`` ... ``tPhn``: ``calibration`` refuses a free
cell of them.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import (
    declare,
    declare_lag,
    factor_use,
)
from equilibria.templates.manage.blocks.income import factor_income_of

# the 16 streams of yg (the set g), each with its family, in model.inc's order
STREAMS: dict[str, str] = {
    "FacNatres": "e_ygTotFacNatres", "FacLab": "e_ygTotFacLab",
    "FacCap": "e_ygTotFacCap", "FacLand": "e_ygTotFacLand", "psb": "e_ygTotpsb",
    "Prd": "e_ygTotPrd", "Phn": "e_ygTotPhn", "VatDom": "e_ygTotVatDom",
    "VatImp": "e_ygTotVatImp", "Exp": "e_ygTotExp", "Imp": "e_ygTotImp",
    "Paf": "e_ygTotPaf", "Emi": "e_ygTotEmi", "EmiXP": "e_ygTotEmiXP",
    "Pit": "e_ygTotPit", "Cit": "e_ygTotCit",
}  # fmt: skip

GOVERNMENT_FAMILIES: tuple[str, ...] = (
    "e_tPit", "e_tCIT", "e_tVat", "e_tPaf", "e_ygPit", "e_ygCit", "e_ygPaf",
    *STREAMS.values(),
    "e_ygTot", "e_ygov", "e_gtax", "e_govTr", "e_primaryBalance",
    "e_fiscalBalance", "e_govBalance", "e_rgovBalance",
)  # fmt: skip

# GAMS's domains of the variables ManageGovernment declares (model.inc:356-374,
# 567-659)
GOVERNMENT_VARIABLES: dict[str, tuple[str, ...]] = {
    "yg": ("g",), "ygTot": (), "ygov": (), "gtax": (), "ygPit": ("h",),
    "ygCit": ("entr",), "ygPaf": ("i",), "primaryBalance": (),
    "fiscalBalance": (), "govBalance": (), "rgovBalance": (), "dgovtax": (),
    "tPIT": ("h",), "tCIT": ("entr",), "tVat": ("i", "n"), "tImp": ("i",),
    "tExp": ("i",), "tFac": ("a", "fpNest"), "tPrd": ("a",), "tpsb": ("a",),
    "tPhn": ("a",),
    "tPIT0": ("h",), "tPITD0": (), "tPITD1": ("h",), "tDr": (), "tPITM0": (),
    "tPITM1": ("h",), "tmAll": (),
    "tCIT0": ("entr",), "tCITD0": (), "tCITD1": ("entr",), "tCITM0": (),
    "tCITM1": ("entr",),
    "tVat0": ("i", "n"), "tVatD0": (), "tVatD1": ("i",), "tVatD2": ("n",),
    "tVatM0": (), "tVatM1": ("i",), "tVatM2": ("n",),
    "tPaf0": ("i", "aa"), "tPafD0": (), "tPafD1": ("i",), "tPafD2": ("aa",),
    "tPafM0": (), "tPafM1": ("i",), "tPafM2": ("aa",),
}  # fmt: skip

# last year's rates, read by the sign of the rate rows
RATE_LAGS: dict[str, tuple[str, ...]] = {
    "tPIT": ("h",), "tCIT": ("entr",), "tVat": ("i", "n"), "tPaf": ("i", "aa"),
}  # fmt: skip


def sign(x: Any) -> Any:
    """GAMS ``sign(x)`` of a Pyomo expression (1, -1 or 0)."""
    return pyo.Expr_if(IF=x > 0, THEN=1, ELSE=pyo.Expr_if(IF=x < 0, THEN=-1, ELSE=0))


class ManageGovernment(LevelBlock):
    """Tax rates, government revenue and the fiscal balances."""

    name: str = Field(default="ManageGovernment")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "g", "h", "entr", "inst", "i", "n", "a", "aa", "oa", "fpNest", "actFp",
            "actFmp", "fmAll", "instTot",
        ]  # fmt: skip
        self.uses = [
            "xfac", "pxfac_preTax", "px", "xp", "pd", "xd", "pmarg", "tmg", "er",
            "pwm", "xm", "xe", "pe", "mdelst", "tPaf", "pa", "xa", "yh", "entrY",
            "transfers", "xfmSup", "pfmSup", "facty", "xfmSupUpdateFac", "corrFac",
            "totTr", "chiTotTr", "gdpmp", "YTaxRedist", "yf", "debtInterest",
            "debtPrincipal", "pgdpmp",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        pos = {s: {e: k for k, e in enumerate(v)} for s, v in el.items()}
        size = {s: len(v) for s, v in el.items()}
        for var, dom in GOVERNMENT_VARIABLES.items():
            declare(self, variables, var, dom, tuple(size[d] for d in dom))
        for var, dom in RATE_LAGS.items():
            declare_lag(self, variables, var, dom, tuple(size[d] for d in dom))

        def goods(name: str) -> set[str]:
            return {el["i"][k] for k in np.nonzero(self.value(name))[0]}

        def nodes(name: str) -> set[str]:
            return {el["fpNest"][k] for k in np.nonzero(self.value(name))[0]}

        def owners(name: str) -> list[str]:
            return [el["oa"][k] for k in np.nonzero(self.value(name))[0]]

        dom_, imp, exp_, arm = (
            goods("iDom"),
            goods("iImp"),
            goods("iExp"),
            goods("iArm"),
        )
        acts = [el["a"][k] for k in np.nonzero(self.value("aact"))[0]]
        gov = [el["inst"][k] for k in np.nonzero(self.value("gov"))[0]]
        taxed_emissions = bool(float(self.value("hasEmit")))
        instfd = [el["inst"][k] for k in np.nonzero(self.value("instfd"))[0]]
        ginv = [o for o in owners("ginv") if self.value("p_yf0")[pos["oa"][o]] != 0]
        flag = self.value("flagXfac")  # (fpNest, a)
        sam_aa = self.value("sam_aa")  # (i, aa)
        vat_free = self.value("tVat_free")
        paf_free = self.value("tPaf_free")
        chi_pd = dict(zip(el["i"], self.value("p_chiPD"), strict=True))
        chi_pe = dict(zip(el["i"], self.value("p_chiPE"), strict=True))
        chi_pa = dict(zip(el["i"], self.value("p_chiPA"), strict=True))
        factors = [f for f in el["actFp"] if f in pos["actFmp"]]
        x_t0, chi_fac = self.value("xfmSup_t0"), self.value("p_chiFac")

        use = factor_use(self)

        def factor_tax(m: Any, kind: set[str]) -> Any:
            """``sum(flagXFac(kind,a,v), tFac·pxfac_preTax·xfac)``, :1690-1711."""
            return sum(
                m.tFac[a, f] * m.pxfac_preTax[f, a] * use(m, f, a)
                for f in el["fpNest"]
                if f in kind
                for a in el["a"]
                if flag[pos["fpNest"][f], pos["a"][a]] != 0
            )

        def output_tax(m: Any, rate: str) -> Any:
            """``sum(aact(a), rate·px·xp)``, :1714-1726."""
            return sum(getattr(m, rate)[a] * m.px[a] * m.xp[a] for a in acts)

        def stream(m: Any, g: str) -> Any:
            if g == "FacNatres":
                return factor_tax(m, nodes("natres"))
            if g == "FacLab":
                return factor_tax(m, nodes("l"))
            if g == "FacCap":
                return factor_tax(m, nodes("cap"))
            if g == "FacLand":
                return factor_tax(m, nodes("actLnd"))
            if g in ("psb", "Prd", "Phn"):
                return output_tax(m, {"psb": "tpsb", "Prd": "tPrd", "Phn": "tPhn"}[g])
            if g == "VatDom":  # :1729
                return sum(
                    (chi_pd[i] * m.pd[i] + m.pmarg[i] * m.tmg[i, "d"])
                    * m.tVat[i, "d"]
                    * m.xd[i]
                    for i in el["i"]
                    if i in dom_
                )
            if g == "VatImp":  # :1735
                return sum(
                    (m.er * m.pwm[i] * (1 + m.tImp[i]) + m.pmarg[i] * m.tmg[i, "m"])
                    * m.tVat[i, "m"]
                    * m.xm[i]
                    for i in el["i"]
                    if i in imp
                )
            if g == "Exp":  # :1741
                return sum(
                    m.xe[i] * chi_pe[i] * m.pe[i] * m.tExp[i]
                    for i in el["i"]
                    if i in exp_
                )
            if g == "Imp":  # :1746
                return sum(
                    (m.xm[i] + m.mdelst[i]) * m.pwm[i] * m.er * m.tImp[i]
                    for i in el["i"]
                    if i in imp
                )
            if g == "Paf":  # :1756
                return sum(m.ygPaf[i] for i in el["i"] if i in arm)
            if g in ("Emi", "EmiXP"):  # :1772, 1787, $ hasEmit
                if not taxed_emissions:
                    return 0
                revenue = m.ygEmi if g == "Emi" else m.ygEmiXP
                return sum(revenue[a] for a in el["aa" if g == "Emi" else "a"])
            if g == "Pit":
                return sum(m.ygPit[h] for h in el["h"])
            if g == "Cit":
                return sum(m.ygCit[e] for e in el["entr"])
            raise ValueError(f"ManageGovernment: no revenue row for yg({g!r})")

        def yg_rule(g: str) -> Any:
            def rule(m: Any, idx: tuple[str, ...]) -> Any:
                if idx != (g,):
                    return None
                return m.yg[g] == stream(m, g)

            return rule

        def rate_factor(m: Any, lag: Any) -> Any:
            return sign(lag) * (m.tmAll - 1) + 1

        def tpit(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.tPIT[h] == (m.tPIT0[h] + (m.tPITD0 + m.tPITD1[h])) * m.tDr * (
                m.tPITM0 * m.tPITM1[h] * rate_factor(m, m.tPIT_lag[h])
            )

        def tcit(m: Any, idx: tuple[str, ...]) -> Any:
            (e,) = idx
            return m.tCIT[e] == (m.tCIT0[e] + (m.tCITD0 + m.tCITD1[e])) * m.tDr * (
                m.tCITM0 * m.tCITM1[e] * rate_factor(m, m.tCIT_lag[e])
            )

        def tvat(m: Any, idx: tuple[str, ...]) -> Any:
            i, n = idx
            if i not in arm or vat_free[pos["i"][i], pos["n"][n]] == 0:
                return None
            return m.tVat[i, n] == (
                m.tVat0[i, n] + (m.tVatD0 + m.tVatD1[i] + m.tVatD2[n])
            ) * (
                m.tVatM0 * m.tVatM1[i] * m.tVatM2[n] * rate_factor(m, m.tVat_lag[i, n])
            )

        def tpaf(m: Any, idx: tuple[str, ...]) -> Any:
            i, a = idx  # tPaf_free is within sam_aa: aaIn and sam(i, aa)
            if paf_free[pos["i"][i], pos["aa"][a]] == 0:
                return None
            return m.tPaf[i, a] == (
                m.tPaf0[i, a] + (m.tPafD0 + m.tPafD1[i] + m.tPafD2[a])
            ) * (
                m.tPafM0 * m.tPafM1[i] * m.tPafM2[a] * rate_factor(m, m.tPaf_lag[i, a])
            )

        def ygpit(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.ygPit[h] == m.tPIT[h] * m.yh[h]

        def ygcit(m: Any, idx: tuple[str, ...]) -> Any:
            (e,) = idx
            return m.ygCit[e] == m.tCIT[e] * m.entrY[e]

        def ygpaf(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in arm:
                return None
            k = pos["i"][i]
            return m.ygPaf[i] == sum(
                m.tPaf[i, a] * chi_pa[i] * m.pa[i] * m.xa[i, a]
                for a in el["aa"]
                if sam_aa[k, pos["aa"][a]] != 0
            )

        def ygtot(m: Any, idx: tuple[str, ...]) -> Any:
            return m.ygTot == sum(m.yg[g] for g in el["g"])

        def ygov(m: Any, idx: tuple[str, ...]) -> Any:
            return m.ygov == sum(m.yg[g] for g in el["g"]) + sum(
                sum(m.transfers[o, j] for j in el["inst"])
                + factor_income_of(m, o, factors, pos, x_t0, chi_fac)
                for o in gov
            )

        def gtax(m: Any, idx: tuple[str, ...]) -> Any:
            return m.gtax == m.dgovtax * m.ygov

        def govtr(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in gov:
                return None
            return m.totTr[i] == m.chiTotTr[i] * m.gdpmp

        def primary(m: Any, idx: tuple[str, ...]) -> Any:
            return m.primaryBalance == (
                m.ygov
                - m.gtax
                - sum(m.totTr[o] for o in gov)
                - m.YTaxRedist
                - sum(m.yf[o] for o in gov)
                - sum(m.yf[o] for o in ginv)
            )

        def fiscal(m: Any, idx: tuple[str, ...]) -> Any:
            return m.fiscalBalance == m.primaryBalance - sum(
                m.debtInterest[i] for i in instfd
            )

        def balance(m: Any, idx: tuple[str, ...]) -> Any:
            return m.govBalance == m.fiscalBalance - sum(
                m.debtPrincipal[i] for i in instfd
            )

        def rbalance(m: Any, idx: tuple[str, ...]) -> Any:
            return m.rgovBalance * m.pgdpmp == m.govBalance

        return [
            eq("e_tPit", ("h",), tpit),
            eq("e_tCIT", ("entr",), tcit),
            eq("e_tVat", ("i", "n"), tvat),
            eq("e_tPaf", ("i", "aa"), tpaf),
            eq("e_ygPit", ("h",), ygpit),
            eq("e_ygCit", ("entr",), ygcit),
            eq("e_ygPaf", ("i",), ygpaf),
            *(eq(fam, ("g",), yg_rule(g)) for g, fam in STREAMS.items()),
            eq("e_ygTot", (), ygtot),
            eq("e_ygov", (), ygov),
            eq("e_gtax", (), gtax),
            eq("e_govTr", ("inst",), govtr),
            eq("e_primaryBalance", (), primary),
            eq("e_fiscalBalance", (), fiscal),
            eq("e_govBalance", (), balance),
            eq("e_rgovBalance", (), rbalance),
        ]
