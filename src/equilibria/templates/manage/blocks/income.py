"""MANAGE's institutions (design, group E): household and enterprise income,
saving and transfers.

``ManageIncome`` writes (``data/manage/gams/inc/model.inc``):

- ``e_yh`` (:1603), household income: the factors it supplies (where
  ``xfmSup.l(t0)`` is not 0), its share ``p_chiFac`` of each factor's income,
  the transfers it receives and the debt payments it is owed;
- ``e_yhDsp`` (:1623), after the income tax and its own transfers;
- ``e_savh`` (:1629) and ``e_pindh`` (:1638), saving as an additive CET
  between saving and consumption, with the price index of the two; the
  shifter ``chims`` enters as ``chims`` or ``1/chims`` by the sign of
  ``p_aSav``;
- ``e_aps`` (:1651), ``e_hhtr`` (:1656), ``e_yfh`` (:1662: what is left
  is spent, ``yf``);
- ``e_entrY`` (:1890), ``e_savEntr`` (:1909), ``e_entrTr`` (:1916), the same
  for enterprises (the markups and R&D of the endogenous technology are off:
  ``calibration`` checks them);
- ``e_dtransfers`` (:1931), domestic transfers as shares of each payer's
  total, and ``e_rowtransfers`` (:1938), the transfers from abroad, in foreign
  currency, a pin: ``transfers = er·rowtransfers``.

``mapInst`` is the identity on ``inst`` in GHA (``calibration`` checks it), so
its sums are written as one term. ``xfd`` is declared here: ``model_def.inc:51``
pairs it with ``e_yfh`` (the row defines ``yf``, final demand's variable).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import declare

INCOME_FAMILIES: tuple[str, ...] = (
    "e_yh", "e_yhDsp", "e_savh", "e_pindh", "e_aps", "e_hhtr", "e_yfh",
    "e_entrY", "e_savEntr", "e_entrTr", "e_dtransfers", "e_rowtransfers",
)  # fmt: skip

# GAMS's domains of the variables ManageIncome declares (model.inc:304-393, 453)
INCOME_VARIABLES: dict[str, tuple[str, ...]] = {
    "yh": ("h",), "yhDsp": ("h",), "savh": ("h",), "pindh": ("h",), "aps": ("h",),
    "totTr": ("inst",), "xfd": ("oa",), "entrY": ("entr",), "savEntr": ("entr",),
    "transfers": ("inst", "inst"), "xfmSupUpdateFac": ("fmAll", "instTot"),
    "corrFac": ("fpNest",), "chims": (), "chiTotTr": ("inst",),
    "chiTr": ("inst", "inst"), "chiTaxRedist": ("inst",), "YTaxRedist": (),
    "rowtransfers": ("inst",),
}  # fmt: skip


def factor_income_of(
    m: Any,
    i: str,
    factors: list[str],
    pos: dict[str, dict[str, int]],
    x_t0: np.ndarray,
    chi_fac: np.ndarray,
) -> Any:
    """What institution ``i`` earns from factors: the factors it supplies,
    where ``xfmSup.l(t0)`` is not 0, and its shares ``p_chiFac`` of each
    factor's income (model.inc:1608-1613; the same terms in e_ygov, :1820-1823,
    and e_entrY, :1896-1898). ``x_t0`` is over (fmAll, actFmp, instTot),
    ``chi_fac`` over (inst, actFmp)."""
    supplied = sum(
        m.xfmSupUpdateFac[f, i] * m.xfmSup[f, f, i] * m.pfmSup[f, f, i] * m.corrFac[f]
        for f in factors
        if x_t0[pos["fmAll"][f], pos["actFmp"][f], pos["instTot"][i]] != 0
    )
    # p_chiFac is a number here: groups E and F both read it
    chi = {f: float(chi_fac[pos["inst"][i], pos["actFmp"][f]]) for f in factors}
    shares = sum(m.facty[f] * chi[f] for f in factors if chi[f] != 0)
    return supplied + shares


class ManageIncome(LevelBlock):
    """Household and enterprise income, saving and transfers."""

    name: str = Field(default="ManageIncome")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "h", "entr", "inst", "instp", "oa", "fmAll", "actFmp", "actFp", "instTot", "fpNest",
        ]  # fmt: skip
        self.uses = [
            "xfmSup", "pfmSup", "facty", "debtPay", "tPIT", "tCIT", "FundPrice",
            "pgdpmp", "pf", "yf", "er",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        pos = {s: {e: k for k, e in enumerate(v)} for s, v in el.items()}
        for var, dom in INCOME_VARIABLES.items():
            declare(self, variables, var, dom, tuple(len(el[d]) for d in dom))
        for name, dom in (
            ("p_aSav", ("h",)),
            ("p_omegaSav", ("h",)),
            ("p_aSavEntr", ("entr",)),
            ("p_omegaSavEntr", ("entr",)),
        ):
            self.param(parameters, name, dom)

        def flag(name: str) -> set[str]:
            return {el["inst"][k] for k in np.nonzero(self.value(name))[0]}

        gov, row, dinst = flag("gov"), flag("row"), flag("dinst")
        sam = self.value("sam_inst")
        chi_fac = self.value("p_chiFac")  # (inst, actFmp)
        x_t0 = self.value("xfmSup_t0")  # (fmAll, actFmp, instTot)
        a_sav = dict(zip(el["h"], self.value("p_aSav"), strict=True))
        om_sav = dict(zip(el["h"], self.value("p_omegaSav"), strict=True))
        factors = [f for f in el["actFp"] if f in pos["actFmp"]]

        def factor_income(m: Any, i: str) -> Any:
            return factor_income_of(m, i, factors, pos, x_t0, chi_fac)

        def received(m: Any, i: str) -> Any:
            return sum(m.transfers[i, j] for j in el["inst"])

        def chims(m: Any, h: str) -> Any:
            return m.chims if a_sav[h] > 0 else 1 / m.chims

        def power(h: str) -> float:
            return float(np.sign(a_sav[h]) * om_sav[h])

        def yh(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.yh[h] == factor_income(m, h) + received(m, h) + m.debtPay[h]

        def yhdsp(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.yhDsp[h] == m.yh[h] * (1 - m.tPIT[h]) - m.totTr[h]

        def savh(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.savh[h] == chims(m, h) * m.yhDsp[h] * m.p_aSav[h] * (
                m.FundPrice * m.pgdpmp / m.pindh[h]
            ) ** power(h)

        def pindh(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            share = m.p_aSav[h] * chims(m, h)
            return m.pindh[h] == (
                share * (m.FundPrice * m.pgdpmp) ** power(h)
                + (1 - share) * m.pf[h] ** power(h)
            ) ** (1 / power(h))

        def aps(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.aps[h] == m.savh[h] / m.yhDsp[h]

        def hhtr(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in el["h"]:
                return None
            return m.totTr[i] == m.chiTotTr[i] * m.yh[i]

        def yfh(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return m.yf[h] == m.yhDsp[h] - m.savh[h]

        def entry(m: Any, idx: tuple[str, ...]) -> Any:
            (e,) = idx
            return m.entrY[e] == factor_income(m, e) + received(m, e) + m.debtPay[e]

        def saventr(m: Any, idx: tuple[str, ...]) -> Any:
            (e,) = idx
            return (
                m.savEntr[e]
                == m.chims
                * m.entrY[e]
                * (1 - m.tCIT[e])
                * m.p_aSavEntr[e]
                * m.FundPrice ** m.p_omegaSavEntr[e]
            )

        def entrtr(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in el["entr"]:
                return None
            return m.totTr[i] == m.entrY[i] * (1 - m.tCIT[i]) - m.savEntr[i]

        def dtransfers(m: Any, idx: tuple[str, ...]) -> Any:
            i, d = idx
            if d not in dinst or sam[pos["inst"][i], pos["inst"][d]] == 0:
                return None
            redist = m.chiTaxRedist[i] * m.YTaxRedist if d in gov else 0
            return m.transfers[i, d] == m.chiTr[i, d] * m.totTr[d] + redist

        def rowtransfers(m: Any, idx: tuple[str, ...]) -> Any:
            i, p = idx
            if p not in row or sam[pos["inst"][i], pos["inst"][p]] == 0:
                return None
            return m.transfers[i, p] == m.er * m.rowtransfers[i]

        pair = ("inst", "instp")
        return [
            eq("e_yh", ("h",), yh),
            eq("e_yhDsp", ("h",), yhdsp),
            eq("e_savh", ("h",), savh),
            eq("e_pindh", ("h",), pindh),
            eq("e_aps", ("h",), aps),
            eq("e_hhtr", ("inst",), hhtr),
            eq("e_yfh", ("h",), yfh),
            eq("e_entrY", ("entr",), entry),
            eq("e_savEntr", ("entr",), saventr),
            eq("e_entrTr", ("inst",), entrtr),
            eq("e_dtransfers", pair, dtransfers),
            eq("e_rowtransfers", pair, rowtransfers),
        ]
