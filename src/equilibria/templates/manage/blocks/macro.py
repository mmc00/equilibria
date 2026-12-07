"""MANAGE's macro aggregates and the closure's rows (design, group J).

``ManageMacro`` writes (``data/manage/gams/inc/model.inc``):

- ``e_totexp`` (:3233), ``e_rtotexp`` (:3238) and ``e_pexp`` (:3243): nominal
  and real exports (at ``er.l(t0)``, ``pwe.l(t0)``) and their price index;
  ``e_totimp``, ``e_rtotimp``, ``e_pimp`` (:3248-3258) the same for imports,
  stocks ``mdelst`` included;
- ``e_gdpmp`` (:3263) and ``e_rgdpmp`` (:3268), nominal and real GDP over the
  final demanders with a ``p_yf0`` (no stock changes: ``ifDelSt = 0``);
  ``e_pgdpmp`` (:3273), the deflator;
- ``e_savf`` (:3148), foreign saving a fixed share of nominal GDP
  (``0 = savf - savfGDP·gdpmp/er``, savfExoRel), where ``botGDP`` is free;
- ``e_rshrGDPGov`` (:3328), government consumption the base share of real
  GDP, ``xfd = xfd.l(t0)/rgdpmp.l(t0)·rgdpmp``, where ``xfd``, ``rshrGDP``
  and ``nshrGDP`` are free (``rshrGDPGov_rows``: only g-govt; government
  investment is fixed at 0, iterloop.inc:199);
- ``e_walras`` (:3192), ``e_BOT`` (:3339), ``e_BOTGdp`` (:3344) and
  ``e_cpi`` (:3364), the reporting rows.

The closure is not here: it is which cells are fixed (``<var>_free``). In the
2015 solve ``er`` (the numeraire, iterloop.inc:385-387), ``rgdpmp`` (the GDP
target, :470) and ``savfGDP`` (:651-652) are fixed, and ``chixFacL``, the
uniform labour productivity shifter, is free: ``e_rgdpmp`` is the row that sets
it (model_def.inc:264-270). ``mdelst`` is declared here (fixed: no stocks).
``mapInst`` is the identity (``calibration`` checks it), so e_walras's sums over
``mapInst(row, inst)`` are the rest of the world itself.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import declare
from equilibria.templates.manage.blocks.income import factor_income_of

MACRO_FAMILIES: tuple[str, ...] = (
    "e_totexp", "e_rtotexp", "e_pexp", "e_totimp", "e_rtotimp", "e_pimp",
    "e_gdpmp", "e_rgdpmp", "e_pgdpmp", "e_savf", "e_rshrGDPGov", "e_walras",
    "e_BOT", "e_BOTGdp", "e_cpi",
)  # fmt: skip

# GAMS's domains of the variables ManageMacro declares (model.inc:297, 341,
# 354, 381-383, 520-545, 557, 666); walras has no year in model.inc:545 but
# one in the CONVERT dictionary
MACRO_VARIABLES: dict[str, tuple[str, ...]] = {
    "totExp": (), "rTotExp": (), "pexp": (), "totimp": (), "rtotimp": (),
    "pimp": (), "gdpmp": (), "rgdpmp": (), "pgdpmp": (), "savf": (),
    "savfGDP": (), "er": (), "mdelst": ("i",), "chixFacL": (), "walras": (),
    "bot": (), "botGDP": (), "cpi": (),
}  # fmt: skip


class ManageMacro(LevelBlock):
    """Macro aggregates, the closure's rows and the reporting identities."""

    name: str = Field(default="ManageMacro")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "i", "h", "oa", "inst", "fmAll", "actFmp", "actFp", "instTot",
        ]  # fmt: skip
        self.uses = [
            "pwe", "xe", "pwm", "xm", "yf", "xfd", "transfers", "debtPay", "facty",
            "xfmSupUpdateFac", "xfmSup", "pfmSup", "corrFac", "xa", "paf",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        pos = {s: {e: k for k, e in enumerate(v)} for s, v in el.items()}
        for var, dom in MACRO_VARIABLES.items():
            declare(self, variables, var, dom, tuple(len(el[d]) for d in dom))

        def members(name: str, domain: str) -> list[str]:
            return [el[domain][k] for k in np.nonzero(self.value(name))[0]]

        exports, imports = members("iExp", "i"), members("iImp", "i")
        (row_inst,) = members("row", "inst")
        instf = members("instf", "inst")
        demanders = members("p_yf0", "oa")
        gov_rows = set(members("rshrGDPGov_rows", "oa"))
        chi_pwe = dict(zip(el["i"], self.value("p_chiPWE"), strict=True))
        pwe_t0 = dict(zip(el["i"], self.value("pwe_t0"), strict=True))
        pwm_t0 = dict(zip(el["i"], self.value("pwm_t0"), strict=True))
        xfd_t0 = dict(zip(el["oa"], self.value("xfd_t0"), strict=True))
        er_t0 = float(self.value("er_t0"))
        rgdpmp_t0 = float(self.value("rgdpmp_t0"))
        bot_free = float(self.value("botGDP_free")) != 0
        sam_h, pafini = self.value("sam_h"), self.value("p_pafini")  # (i, h)
        cpi_cells = [
            (el["i"][k], el["h"][j], float(pafini[k, j]))
            for k, j in zip(*np.nonzero(sam_h), strict=True)
        ]
        factors = [f for f in el["actFp"] if f in pos["actFmp"]]
        x_t0, chi_fac = self.value("xfmSup_t0"), self.value("p_chiFac")

        def row(lhs: Any, rhs: Any) -> Any:
            return lhs - rhs == 0

        def totexp(m: Any, idx: tuple[str, ...]) -> Any:
            value = sum(chi_pwe[i] * m.pwe[i] * m.xe[i] for i in exports)
            return row(m.totExp, m.er * value)

        def rtotexp(m: Any, idx: tuple[str, ...]) -> Any:
            volume = sum(chi_pwe[i] * pwe_t0[i] * m.xe[i] for i in exports)
            return row(m.rTotExp, er_t0 * volume)

        def pexp(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.rTotExp * m.pexp, m.totExp)

        def totimp(m: Any, idx: tuple[str, ...]) -> Any:
            value = sum(m.pwm[i] * (m.xm[i] + m.mdelst[i]) for i in imports)
            return row(m.totimp, m.er * value)

        def rtotimp(m: Any, idx: tuple[str, ...]) -> Any:
            volume = sum(pwm_t0[i] * (m.xm[i] + m.mdelst[i]) for i in imports)
            return row(m.rtotimp, er_t0 * volume)

        def pimp(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.rtotimp * m.pimp, m.totimp)

        def gdpmp(m: Any, idx: tuple[str, ...]) -> Any:
            spent = sum(m.yf[f] for f in demanders)
            return row(m.gdpmp, spent + m.totExp - m.totimp)

        def rgdpmp(m: Any, idx: tuple[str, ...]) -> Any:
            spent = sum(m.xfd[f] for f in demanders)
            return row(m.rgdpmp, spent + m.rTotExp - m.rtotimp)

        def pgdpmp(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.pgdpmp, m.gdpmp / m.rgdpmp)

        def savf(m: Any, idx: tuple[str, ...]) -> Any:
            if not bot_free:
                return None
            # 0 =e= [savf - savfGDP·gdpmp/er]: GAMS's row is 0 - [.]
            return row(0, m.savf - m.savfGDP * m.gdpmp / m.er)

        def rshrgdpgov(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx
            if f not in gov_rows:
                return None
            return row(m.xfd[f], xfd_t0[f] / rgdpmp_t0 * m.rgdpmp)

        def walras(m: Any, idx: tuple[str, ...]) -> Any:
            w = row_inst
            transfers = sum(m.transfers[i, w] - m.transfers[w, i] for i in el["inst"])
            debt = sum(m.debtPay[i] for i in instf)
            income = factor_income_of(m, w, factors, pos, x_t0, chi_fac)
            return row(m.walras - m.savf * m.er, m.bot + transfers - debt - income)

        def bot(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.bot, m.totExp - m.totimp)

        def botgdp(m: Any, idx: tuple[str, ...]) -> Any:
            return row(m.botGDP, m.bot / m.gdpmp)

        def cpi(m: Any, idx: tuple[str, ...]) -> Any:
            spent = sum(m.xa[i, h] * m.paf[i, h] for i, h, _ in cpi_cells)
            base = sum(m.xa[i, h] * p for i, h, p in cpi_cells)
            return row(m.cpi, spent / base)

        return [
            eq("e_totexp", (), totexp),
            eq("e_rtotexp", (), rtotexp),
            eq("e_pexp", (), pexp),
            eq("e_totimp", (), totimp),
            eq("e_rtotimp", (), rtotimp),
            eq("e_pimp", (), pimp),
            eq("e_gdpmp", (), gdpmp),
            eq("e_rgdpmp", (), rgdpmp),
            eq("e_pgdpmp", (), pgdpmp),
            eq("e_savf", (), savf),
            eq("e_rshrGDPGov", ("oa",), rshrgdpgov),
            eq("e_walras", (), walras),
            eq("e_BOT", (), bot),
            eq("e_BOTGdp", (), botgdp),
            eq("e_cpi", (), cpi),
        ]


class ManageMacroNoGovShare(ManageMacro):
    """``ManageMacro`` without ``e_rshrGDPGov``, for a closure that fixes every
    share it would define (gov_spending holds rshrGDP(gov): ``.range = 0``, so
    GAMS drops the row, model.inc:3328). An ``@overwrite`` of ``ManageMacro``
    (ADR-0004): the backend refuses a row family with no row."""

    name: str = Field(default="ManageMacro")

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        if np.any(self.value("rshrGDPGov_rows")):
            raise ValueError("e_rshrGDPGov has rows: use ManageMacro")
        rows = super().setup(set_manager, parameters, variables)
        return [r for r in rows if r.name != "e_rshrGDPGov"]
