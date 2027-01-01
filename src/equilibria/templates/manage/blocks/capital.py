"""MANAGE's investment, capital stock and rates of return (design, group H).

``ManageCapital`` writes (``data/manage/gams/inc/model.inc``):

- ``e_inv`` (:2157), on ``inv``: the saving-investment balance, investment is
  the private funds, a government deficit (a smooth max:
  ``-ncpVUpow(0, -govBalance - max(1e-7, 1e-7·ygov.l(t-1)),
  max(1e-7, 1e-7·|ygov.l(t-1)|))``) and foreign saving less new foreign debt
  (the stock changes, adaptive investment and R&D terms are off:
  ``calibration`` checks them);
- ``e_prodInv`` (:2008), productive investment: private investment plus the
  productive share ``p_phiPcInv`` of government investment;
- ``e_kstocke`` (:2002), next year's stock; ``e_grK`` (:3186), its growth;
- ``e_rorc`` (:2026), the rent over the investment price less depreciation,
  kept above 0 by ``-ncpVUpow(-1e-10, -(.), 1e-7)``; ``e_rore`` (:1985), the
  expected return, ``rorc·(kstocke/kstock)^epsRoRE`` (savfExoRel, not
  forward-looking); ``e_ror`` (:2046), ``ror/ror.l(t0) = p_chiRor`` (the
  ``epsRor.l(t0) = 0`` branch: a pin);
- ``e_kaps`` (:2052), capital in use ``ror·kstock``; ``e_depr`` (:2031), the
  activities' depreciation rates weighted by their capital (where
  ``xfmSup.l(t0)`` is not 0);
- ``e_kstock`` (:3558), where ``kstock`` is free: last year's stock less
  depreciation plus last year's productive investment, all levels
  (``kstock.l(t-1)``, ``depr.l(t-1)``, ``prodInv.l(t-1)``, the lags): a pin;
- ``e_trent`` (:2918), the rent is the price of capital ``pfmSup``;
  ``e_trentAvg`` (:3017), capital income over ``kaps``; ``e_atCap`` (:2903),
  the capital supply shifter ``atFmSup`` moves with ``kaps``. With old and new
  capital (``ifVint``) ``ManageVintages`` writes the market in the place of these
  two, ``e_trent`` and ``e_atCap``.

``e_atCap`` exists where ``atFmSup.l(t)`` is not 0 at the solve's start
(model.inc:2903); the block reads that condition at the 2014 level.
``deprA`` and ``epsRoRE`` are fixed variables in GAMS and here.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pyomo.environ as pyo
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import declare, declare_lag
from equilibria.templates.manage.intrinsics import ncp_vu_pow_expr

CAPITAL_FAMILIES: tuple[str, ...] = (
    "e_inv", "e_prodInv", "e_kstocke", "e_rorc", "e_rore", "e_ror", "e_kaps",
    "e_depr", "e_kstock", "e_grK", "e_trent", "e_trentAvg", "e_atCap",
)  # fmt: skip

# GAMS's domains of the variables ManageCapital declares (model.inc:339-352,
# 457-466, 448)
CAPITAL_VARIABLES: dict[str, tuple[str, ...]] = {
    "prodInv": (), "kstocke": (), "kstock": (), "rorc": (), "rore": (), "ror": (),
    "kaps": (), "depr": (), "grK": (), "trent": (), "trentAvg": (),
    "atFmSup": ("fmAll", "instTot", "v"), "deprA": ("a",), "epsRoRE": (),
}  # fmt: skip

CAPITAL_LAGS: tuple[str, ...] = ("kstock", "depr", "prodInv")

# the constants of the rows (model.inc:2027, 2161-2162)
RORC_FLOOR, RORC_MU, DEFICIT_MU = -1e-10, 1e-7, 1e-7
SUM_INST = "sumInst"


class ManageCapital(LevelBlock):
    """Investment, the capital stock and the rates of return."""

    name: str = Field(default="ManageCapital")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "oa", "a", "fmAll", "actFmp", "actFp", "instTot", "fpNest",
        ]  # fmt: skip
        self.uses = [
            "yf", "FundP", "FundF", "govBalance", "ygov_lag", "er", "savf", "xfd",
            "pf", "xfmSup", "pfmSup", "facty", "xfmSupUpdateFac",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        pos = {s: {e: k for k, e in enumerate(v)} for s, v in el.items()}
        for var, dom in CAPITAL_VARIABLES.items():
            kept = tuple(d for d in dom if d != "v")
            declare(self, variables, var, kept, tuple(len(el[d]) for d in kept))
        for var in CAPITAL_LAGS:
            declare_lag(self, variables, var, (), ())

        def members(name: str, domain: str) -> list[str]:
            return [el[domain][k] for k in np.nonzero(self.value(name))[0]]

        inv, ginv = members("inv", "oa"), members("ginv", "oa")
        # cap is a subset of fpNest, fmAll, actFmp and actFp: matched by name
        cap = members("cap", "fpNest")
        phi = dict(zip(el["oa"], self.value("p_phiPcInv"), strict=True))
        nonprod = dict(zip(el["oa"], self.value("p_nonProdInv"), strict=True))
        chi_ror = float(self.value("p_chiRor"))
        ror_t0 = float(self.value("ror_t0"))
        kaps_t0 = float(self.value("kaps_t0"))
        at_t0 = self.value("atFmSup_t0")  # (fmAll, instTot)
        x_t0 = self.value("xfmSup_t0")  # (fmAll, actFmp, instTot)
        at_base = np.asarray(self.start["atFmSup"], dtype=float)
        kstock_free = float(self.value("kstock_free")) != 0
        acts = [a for a in el["a"] if a in pos["fmAll"]]

        def x0(node: str, f: str, i: str) -> float:
            return float(x_t0[pos["fmAll"][node], pos["actFmp"][f], pos["instTot"][i]])

        # the capital of each activity in e_depr (model.inc:2033)
        depr_cells = [
            (a, c) for a in acts for c in cap
            if c in pos["actFmp"] and x0(a, c, SUM_INST) != 0
        ]  # fmt: skip

        def row(lhs: Any, rhs: Any) -> Any:
            return lhs - rhs == 0

        def inv_row(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx
            if f not in inv:
                return None
            lag = m.ygov_lag
            shift = pyo.Expr_if(IF=lag >= 1, THEN=DEFICIT_MU * lag, ELSE=DEFICIT_MU)
            size = abs(lag)
            mu = pyo.Expr_if(IF=size >= 1, THEN=DEFICIT_MU * size, ELSE=DEFICIT_MU)
            deficit = ncp_vu_pow_expr(0, -m.govBalance - shift, mu)
            return row(m.yf[f], m.FundP - deficit + m.er * m.savf - m.FundF)

        def prodinv(m: Any, idx: tuple[str, ...]) -> Any:
            public = sum(m.xfd[g] for g in ginv)
            return row(
                m.prodInv,
                sum(m.xfd[f] + phi[f] * public - nonprod[f] for f in inv),
            )

        def kstocke(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.kstocke, (1 - m.depr) * m.kstock + m.prodInv)

        def rorc(m: Any, idx: tuple[str, ...]) -> Any:
            price = sum(m.pf[f] for f in inv)
            net = m.trent / price - m.depr
            return row(m.rorc, -ncp_vu_pow_expr(RORC_FLOOR, -net, RORC_MU))

        def rore(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.rore, m.rorc * (m.kstocke / m.kstock) ** m.epsRoRE)

        def ror(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.ror / ror_t0, chi_ror)

        def kaps(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.kaps, m.ror * m.kstock)

        def depr(m: Any, idx: tuple[str, ...]) -> Any:
            weighted = sum(m.xfmSup[a, c, SUM_INST] * m.deprA[a] for a, c in depr_cells)
            total = sum(m.xfmSup[a, c, SUM_INST] for a, c in depr_cells)
            return row(m.depr, weighted / total)

        def kstock(m: Any, idx: tuple[str, ...]) -> Any:
            if not kstock_free:
                return None
            return row(m.kstock, (1 - m.depr_lag) * m.kstock_lag + m.prodInv_lag)

        def grk(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.prodInv, m.kstock * (m.grK + m.depr))

        def trent(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.trent, sum(m.pfmSup[c, c, SUM_INST] for c in cap))

        def trentavg(m: Any, idx: tuple[str, ...]) -> Any:
            income = sum(m.facty[c] for c in cap if c in pos["actFp"])
            return row(m.trentAvg, income / m.kaps)

        def atcap(m: Any, idx: tuple[str, ...]) -> Any:
            f, i = idx
            if f not in cap or f not in pos["actFmp"] or x0(f, f, i) == 0:
                return None
            j, k = pos["fmAll"][f], pos["instTot"][i]
            if at_base[j, k] == 0:
                return None
            return row(
                m.kaps / kaps_t0,
                m.xfmSupUpdateFac[f, i] * m.atFmSup[f, i] / float(at_t0[j, k]),
            )

        rows = [
            eq("e_inv", ("oa",), inv_row),
            eq("e_prodInv", (), prodinv),
            eq("e_kstocke", (), kstocke),
            eq("e_rorc", (), rorc),
            eq("e_rore", (), rore),
            eq("e_ror", (), ror),
            eq("e_kaps", (), kaps),
            eq("e_depr", (), depr),
            eq("e_kstock", (), kstock),
            eq("e_grK", (), grk),
            eq("e_trentAvg", (), trentavg),
        ]
        if float(self.value("ifVint")) != 0:
            return rows
        return [
            *rows,
            eq("e_trent", (), trent),
            eq("e_atCap", ("fmAll", "instTot"), atcap),
        ]
