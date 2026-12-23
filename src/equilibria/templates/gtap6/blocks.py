"""GTAP 6.2's model-specific blocks: what no shared block covers (design,
"Equation by equation" and "Block map"). Each row names its TABLO equation.

The nests are five ``CESTree`` instances (``calibration``); the CDE private
demand is the shared ``CDEDemand``. These blocks hold the rest: the shifter
products, the links between the firm tree and the commodity, the tax wedges,
bilateral prices, margins, markets, the regional household, the global bank
and the three Divisia rows that sit inside the solve. No shared block has
GTAP's regional household, global bank or bilateral margins, and
``AgentPrices`` (``price(good)``) cannot take a price indexed by the agent's
own region (``pfd(i,j,r) = tfd pm(i,r)`` with the agent ``j.r``): its index
domain does not fit, so the wedges are here (Decision 5, see the log).
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pyomo.environ as pyo
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.blocks.production import CESTree
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.gtap6.calibration import GOV, IMP, OUT, TOT, VA, leaf, pair

FREE = float("-inf")  # lower bound of a level that may be negative or zero
# lower bound of every other level: 0, not the shared 1e-5 floor, because the
# scaled data (calibration.SCALE) has live cells down to 1e-11 (3x3)
FLOOR = 0.0


class LeafTree(CESTree):
    """A ``CESTree`` whose children are all leaves (the household, import and
    CET nests): it has no node-to-node edge, so its node demand family has no
    row, and the Pyomo backend refuses a family with no row. This subclass
    leaves that empty family out; every other row is the shared block's."""

    name: str = Field(default="LeafTree")

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        rows = super().setup(set_manager, parameters, variables)
        if np.asarray(self.value(self.alpha)).any():
            raise ValueError(f"LeafTree {self.name}: {self.alpha} has node edges")
        return [r for r in rows if r.name != f"e_{self.prefix}{self.quantity}"]


def _el(set_manager: Any, name: str) -> tuple[str, ...]:
    return tuple(set_manager.get(name).elements)


def _shape(set_manager: Any, *names: str) -> tuple[int, ...]:
    return tuple(len(_el(set_manager, n)) for n in names)


class _Gtap6Block(LevelBlock):
    """A GTAP 6 block: the dataset's set roles from the set manager."""

    def roles(self, sm: Any) -> dict[str, tuple[str, ...]]:
        endw, prod = _el(sm, "ENDW"), _el(sm, "PROD")
        trad = _el(sm, "TRAD")
        return {
            "reg": _el(sm, "REG"), "trad": trad, "marg": _el(sm, "MARG"),
            "endw": endw, "endws": _el(sm, "ENDWS"), "prod": prod,
            "nsav": _el(sm, "NSAV"),
            "endwm": tuple(e for e in endw if e not in _el(sm, "ENDWS")),
            "cgds": tuple(j for j in prod if j not in trad),
        }  # fmt: skip

    def decl(self, variables: Any, sm: Any, name: str, dom: tuple[str, ...],
             lower: float | None = None) -> None:  # fmt: skip
        low = FLOOR if lower is None else lower
        self.var(variables, name, dom, _shape(sm, *dom), lower=low)


class Shifters(_Gtap6Block):
    """The firm tree's shifters as the TABLO's products of instruments
    (AOWORLD, AVAWORLD, AFWORLD, AFEWORLD; ``avaall`` is omitted, so 1):
    ``LAMF(out,j.r) = AOSEC AOREG AOALL``, ``LAMF(va,j.r) = AVASEC AVAREG``,
    ``LAMF(i,j.r) = AFCOM AFSEC AFREG AFALL``, ``LAMF(e,j.r) = AFECOM AFESEC
    AFEREG AFEALL``. Every GTAP shifter enters as ``p - a``, the tree's ``p/λ``,
    so ``λ = A`` (design, "Shifter directions")."""

    name: str = Field(default="Shifters")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["FNODE", "FOWN", "PROD", "REG", "TRAD", "ENDW"]
        self.uses = ["LAMF"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        for name, dom in (
            ("AOSEC", ("PROD",)), ("AOREG", ("REG",)), ("AOALL", ("PROD", "REG")),
            ("AVASEC", ("PROD",)), ("AVAREG", ("REG",)), ("AFCOM", ("TRAD",)),
            ("AFSEC", ("PROD",)), ("AFREG", ("REG",)),
            ("AFALL", ("TRAD", "PROD", "REG")), ("AFECOM", ("ENDW",)),
            ("AFESEC", ("PROD",)), ("AFEREG", ("REG",)),
            ("AFEALL", ("ENDW", "PROD", "REG")),
        ):  # fmt: skip
            self.decl(variables, sm, name, dom)
        endw, trad = set(ro["endw"]), set(ro["trad"])

        def lam(m: Any, idx: tuple[str, ...]) -> Any:
            n, o = idx
            j, r = o.rsplit(".", 1)
            if n == OUT:
                rhs = m.AOSEC[j] * m.AOREG[r] * m.AOALL[j, r]
            elif n == VA:
                rhs = m.AVASEC[j] * m.AVAREG[r]
            elif n in trad:
                rhs = m.AFCOM[n] * m.AFSEC[j] * m.AFREG[r] * m.AFALL[n, j, r]
            elif n in endw:
                rhs = m.AFECOM[n] * m.AFESEC[j] * m.AFEREG[r] * m.AFEALL[n, j, r]
            else:
                raise ValueError(f"no shifter for node {n}")
            return m.LAMF[n, o] == rhs

        return [eq("e_lamf", ("FNODE", "FOWN"), lam)]


class FirmLinks(_Gtap6Block):
    """The firm tree's top is effective output ``QO/AO`` at ``PS AO``:
    ``QO(j,r) = QFT(out,j.r) AO`` and ``PS(j,r) AO = PFT(out,j.r)
    PROFITSLACK(j,r)`` (ZEROPROFITS; VADEMAND and INTDEMAND are the tree's
    demand rows under it). The tree's top-shifter flag is not used: it is not
    written for trees with leaves."""

    name: str = Field(default="FirmLinks")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["PROD", "REG", "NSAV", "FNODE", "FOWN"]
        self.uses = ["QO", "PS", "QFT", "PFT", "LAMF"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        self.decl(variables, sm, "PROFITSLACK", ("PROD", "REG"))

        def qo(m: Any, idx: tuple[str, ...]) -> Any:
            j, r = idx
            o = pair(j, r)
            return m.QO[j, r] == m.QFT[OUT, o] * m.LAMF[OUT, o]

        def ps(m: Any, idx: tuple[str, ...]) -> Any:
            j, r = idx
            o = pair(j, r)
            return m.PS[j, r] * m.LAMF[OUT, o] == m.PFT[OUT, o] * m.PROFITSLACK[j, r]

        return [eq("e_qo_link", ("PROD", "REG"), qo),
                eq("e_zeroprofits", ("PROD", "REG"), ps)]  # fmt: skip


class TaxWedges(_Gtap6Block):
    """Agent prices as powers of the market price (OUTPUTPRICES,
    FACTORINCPRICES, DMNDDPRICE, DMNDIPRICES, MPFACTPRICE, SPFACTPRICE,
    PHHDPRICE with TPDSHIFT, PHHIPRICES with TPMSHIFT, GHHDPRICE, GHHIPRICES).
    The omitted powers (tfd, tfm, tf, tpd, tpm, tgd, tgm) are constants at
    their base values (``tfd0 = VDFA/VDFM``...); ``TO`` and ``TP`` are
    instruments."""

    name: str = Field(default="TaxWedges")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["NSAV", "REG", "HLEAF", "FOWN", "FNODE", "TRAD",
                              "ENDW", "ENDWS", "PROD", "INODE", "IMPO", "EOWN"]  # fmt: skip
        self.uses = ["PM", "PS", "PIMT", "PFT", "PMES"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        trad, endws = ro["trad"], set(ro["endws"])
        for p, dom in (("tfd0", ("TRAD", "PROD", "REG")), ("tfm0", ("TRAD", "PROD", "REG")),
                       ("tf0", ("ENDW", "PROD", "REG")), ("tpd0", ("TRAD", "REG")),
                       ("tpm0", ("TRAD", "REG")), ("tgd0", ("TRAD", "REG")),
                       ("tgm0", ("TRAD", "REG"))):  # fmt: skip
            self.param(parameters, p, dom)
        self.decl(variables, sm, "TO", ("NSAV", "REG"))
        self.decl(variables, sm, "TP", ("REG",))
        for name, dom in (("PFS", ("HLEAF", "FOWN")), ("PPS", ("HLEAF", "REG")),
                          ("PGS", ("HLEAF", "REG"))):  # fmt: skip
            self.decl(variables, sm, name, dom)

        def source(m: Any, g: str, r: str) -> tuple[str, str, Any]:
            i, src = g.rsplit(".", 1)
            p = m.PM[i, r] if src == "dom" else m.PIMT[IMP, pair(i, r)]
            return i, src, p

        def ps(m: Any, idx: tuple[str, ...]) -> Any:
            n, r = idx
            return m.PS[n, r] == m.TO[n, r] * m.PM[n, r]

        def pfs(m: Any, idx: tuple[str, ...]) -> Any:
            g, o = idx
            j, r = o.rsplit(".", 1)
            i, src, p = source(m, g, r)
            power = (m.tfd0 if src == "dom" else m.tfm0)[i, j, r]
            return m.PFS[g, o] == power * p

        def pps(m: Any, idx: tuple[str, ...]) -> Any:
            g, r = idx
            i, src, p = source(m, g, r)
            power = (m.tpd0 if src == "dom" else m.tpm0)[i, r]
            return m.PPS[g, r] == power * m.TP[r] * p

        def pgs(m: Any, idx: tuple[str, ...]) -> Any:
            g, r = idx
            i, src, p = source(m, g, r)
            power = (m.tgd0 if src == "dom" else m.tgm0)[i, r]
            return m.PGS[g, r] == power * p

        def pfe(m: Any, idx: tuple[str, ...]) -> Any:
            e, o = idx
            if e not in ro["endw"]:
                return None
            j, r = o.rsplit(".", 1)
            p = m.PMES[j, pair(e, r)] if e in endws else m.PM[e, r]
            return m.PFT[e, o] == m.tf0[e, j, r] * p

        del trad
        return [
            eq("e_ps", ("NSAV", "REG"), ps),
            eq("e_pfs", ("HLEAF", "FOWN"), pfs),
            eq("e_pps", ("HLEAF", "REG"), pps),
            eq("e_pgs", ("HLEAF", "REG"), pgs),
            eq("e_pfe", ("FNODE", "FOWN"), pfe),
        ]


class BilateralPrices(_Gtap6Block):
    """``PFOB TX TXS = PM`` (EXPRICES: ``pfob = pm - tx - txs``),
    ``PCIF = PFOB + sum_m tau PT/ATMFSD`` (FOBCIF, ``tau = VTWR/VXMD``),
    ``PMS = TM TMS PCIF`` (MKTPRICES) and the report ``PTRANS``
    (TRANSCOSTINDEX, a Leontief price; default shares where VTFSD = 0).
    Declares the import tree's leaves ``QXS(r, i.s)`` and ``PMS(r, i.s)``."""

    name: str = Field(default="BilateralPrices")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["TRAD", "REG", "MARG", "IMPO", "NSAV"]
        self.uses = ["PM", "PT", "ATMFSD"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        marg = ro["marg"]
        self.param(parameters, "tau", ("MARG", "TRAD", "REG", "REG"))
        tau = self.value("tau")
        use = tau.sum(axis=(1, 2, 3))
        tri = ("TRAD", "REG", "REG")
        for name in ("PFOB", "PCIF", "TXS", "TMS", "PTRANS"):
            self.decl(variables, sm, name, tri)
        for name in ("TX", "TM"):
            self.decl(variables, sm, name, ("TRAD", "REG"))
        self.decl(variables, sm, "QXS", ("REG", "IMPO"))
        self.decl(variables, sm, "PMS", ("REG", "IMPO"))
        trad, reg = ro["trad"], ro["reg"]
        ix = {(i, r, s): (a, b, c) for a, i in enumerate(trad)
              for b, r in enumerate(reg) for c, s in enumerate(reg)}  # fmt: skip
        mk = {m: k for k, m in enumerate(marg)}

        def pfob(m: Any, idx: tuple[str, ...]) -> Any:
            i, r, s = idx
            return m.PFOB[i, r, s] * m.TX[i, r] * m.TXS[i, r, s] == m.PM[i, r]

        def pcif(m: Any, idx: tuple[str, ...]) -> Any:
            i, r, s = idx
            a, b, c = ix[i, r, s]
            rhs = m.PFOB[i, r, s]
            for mm in marg:
                t = float(tau[mk[mm], a, b, c])
                if t:
                    rhs = rhs + t * m.PT[mm] / m.ATMFSD[mm, i, r, s]
            return m.PCIF[i, r, s] == rhs

        def pms(m: Any, idx: tuple[str, ...]) -> Any:
            i, r, s = idx
            return m.PMS[r, pair(i, s)] == m.TM[i, s] * m.TMS[i, r, s] * m.PCIF[i, r, s]

        def ptrans(m: Any, idx: tuple[str, ...]) -> Any:
            i, r, s = idx
            a, b, c = ix[i, r, s]
            w = tau[:, a, b, c]
            w = w / w.sum() if w.sum() > 0 else use / use.sum()
            terms = [float(w[k]) * m.PT[mm] / m.ATMFSD[mm, i, r, s]
                     for k, mm in enumerate(marg) if w[k]]  # fmt: skip
            return m.PTRANS[i, r, s] == sum(terms)

        return [eq("e_pfob", tri, pfob), eq("e_pcif", tri, pcif),
                eq("e_pms", tri, pms), eq("e_ptrans", tri, ptrans)]  # fmt: skip


class TradeMargins(_Gtap6Block):
    """``QTMFSD ATMFSD = tau QXS`` (QTRANS_MFSD), ``ATMFSD = ATM ATF ATS ATD``
    (TRANSTECHANGE; ``atall`` omitted), ``QTM = sum QTMFSD`` (TRANS_DEMAND, one
    price ``PT`` per margin, so the sum is exact), and the Cobb-Douglas supply
    of margins: ``PT = prod_r PM(m,r)^theta`` (PTRANSPORT) and
    ``PM(m,r) QST = theta PT QTM`` (TRANSVCES)."""

    name: str = Field(default="TradeMargins")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["MARG", "TRAD", "REG", "IMPO", "NSAV"]
        self.uses = ["QXS", "PM"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        trad, reg = ro["trad"], ro["reg"]
        quad = ("MARG", "TRAD", "REG", "REG")
        self.param(parameters, "theta_t", ("MARG", "REG"))
        self.decl(variables, sm, "QTMFSD", quad)
        self.decl(variables, sm, "ATMFSD", quad)
        for name, dom in (("ATM", ("TRAD",)), ("ATF", ("TRAD",)), ("ATS", ("REG",)),
                          ("ATD", ("REG",)), ("QTM", ("MARG",)), ("PT", ("MARG",)),
                          ("QST", ("MARG", "REG"))):  # fmt: skip
            self.decl(variables, sm, name, dom)
        theta = self.value("theta_t")
        mk = {m: k for k, m in enumerate(ro["marg"])}

        def qtmfsd(m: Any, idx: tuple[str, ...]) -> Any:
            mm, i, r, s = idx
            return m.QTMFSD[idx] * m.ATMFSD[idx] == m.tau[idx] * m.QXS[r, pair(i, s)]

        def atmfsd(m: Any, idx: tuple[str, ...]) -> Any:
            mm, i, r, s = idx
            return m.ATMFSD[idx] == m.ATM[mm] * m.ATF[i] * m.ATS[r] * m.ATD[s]

        def qtm(m: Any, idx: tuple[str, ...]) -> Any:
            (mm,) = idx
            return m.QTM[mm] == sum(m.QTMFSD[mm, i, r, s]
                                    for i in trad for r in reg for s in reg)  # fmt: skip

        def pt(m: Any, idx: tuple[str, ...]) -> Any:
            (mm,) = idx
            rhs = 1.0
            for k, r in enumerate(reg):
                if theta[mk[mm], k]:
                    rhs = rhs * m.PM[mm, r] ** m.theta_t[mm, r]
            return m.PT[mm] == rhs

        def qst(m: Any, idx: tuple[str, ...]) -> Any:
            mm, r = idx
            return m.PM[mm, r] * m.QST[mm, r] == m.theta_t[mm, r] * m.PT[mm] * m.QTM[mm]

        return [
            eq("e_qtmfsd", quad, qtmfsd), eq("e_atmfsd", quad, atmfsd),
            eq("e_qtm", ("MARG",), qtm), eq("e_pt", ("MARG",), pt),
            eq("e_qst", ("MARG", "REG"), qst),
        ]  # fmt: skip


class GoodsMarkets(_Gtap6Block):
    """Market clearing in quantities at one price each (MKTCLTRD_MARG,
    MKTCLTRD_NMRG, MKTCLDOM, MKTCLIMP, MKTCLENDWM, MKTCLENDWS) and the links
    of the sluggish endowments' CET tree (ENDW_PRICE is its dual, ENDW_SUPPLY
    its leaf rows): ``QO(e,r) = QET(tot,e.r) ENDWSLACK``, ``PM(e,r) =
    PET(tot,e.r)``. Declares the commodity levels ``PM``, ``QO``, ``PS`` (over
    NSAV), the tree leaves ``QFS``, ``QPS``, ``QGS`` and the CET leaves
    ``QOES``, ``PMES``."""

    name: str = Field(default="GoodsMarkets")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["NSAV", "REG", "TRAD", "HLEAF", "FOWN", "FNODE",
                              "IMPO", "INODE", "ENDW", "PROD", "EOWN", "CNODE"]  # fmt: skip
        self.uses = ["QXS", "QST", "QIMT", "QFT", "QET", "PET"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        reg, prod, marg = ro["reg"], ro["prod"], set(ro["marg"])
        endws = set(ro["endws"])
        for name in ("PM", "QO", "PS"):
            self.decl(variables, sm, name, ("NSAV", "REG"))
        self.decl(variables, sm, "QDS", ("TRAD", "REG"))
        self.decl(variables, sm, "TRADSLACK", ("TRAD", "REG"))
        self.decl(variables, sm, "ENDWSLACK", ("ENDW", "REG"))
        self.decl(variables, sm, "QFS", ("HLEAF", "FOWN"))
        self.decl(variables, sm, "QPS", ("HLEAF", "REG"))
        self.decl(variables, sm, "QGS", ("HLEAF", "REG"))
        self.decl(variables, sm, "QOES", ("PROD", "EOWN"))
        self.decl(variables, sm, "PMES", ("PROD", "EOWN"))

        def users(m: Any, g: str, r: str) -> Any:
            return (sum(m.QFS[g, pair(j, r)] for j in prod)
                    + m.QPS[g, r] + m.QGS[g, r])  # fmt: skip

        def qo_trad(m: Any, idx: tuple[str, ...]) -> Any:
            i, r = idx
            rhs = m.QDS[i, r] + sum(m.QXS[r, pair(i, s)] for s in reg)
            if i in marg:
                rhs = rhs + m.QST[i, r]
            return m.QO[i, r] == m.TRADSLACK[i, r] * rhs

        def qds(m: Any, idx: tuple[str, ...]) -> Any:
            i, r = idx
            return m.QDS[i, r] == users(m, leaf(i, "dom"), r)

        def qim(m: Any, idx: tuple[str, ...]) -> Any:
            i, r = idx
            return m.QIMT[IMP, pair(i, r)] == users(m, leaf(i, "imp"), r)

        def endw_m(m: Any, idx: tuple[str, ...]) -> Any:
            e, r = idx
            if e in endws:
                return m.QO[e, r] == m.QET[TOT, pair(e, r)] * m.ENDWSLACK[e, r]
            return m.QO[e, r] == m.ENDWSLACK[e, r] * sum(
                m.QFT[e, pair(j, r)] for j in prod
            )

        def endw_p(m: Any, idx: tuple[str, ...]) -> Any:
            e, r = idx
            if e not in endws:
                return None
            return m.PM[e, r] == m.PET[TOT, pair(e, r)]

        def endw_s(m: Any, idx: tuple[str, ...]) -> Any:
            j, o = idx
            e, r = o.rsplit(".", 1)
            return m.QOES[j, o] == m.QFT[e, pair(j, r)]

        return [
            eq("e_qo_trad", ("TRAD", "REG"), qo_trad),
            eq("e_qds", ("TRAD", "REG"), qds),
            eq("e_qim", ("TRAD", "REG"), qim),
            eq("e_qo_endw", ("ENDW", "REG"), endw_m),
            eq("e_pm_endws", ("ENDW", "REG"), endw_p),
            eq("e_qoes", ("PROD", "EOWN"), endw_s),
        ]


class RegionalHousehold(_Gtap6Block):
    """The regional household (design, "Equation by equation"): factor income
    ``FY = sum_e PM QO - delta PCGDS KB`` (FACTORINCOME), the tax revenues as
    current values (TPC ... TIM, TINC; their ratios to income are the
    ``del_taxr*`` reports), ``Y = INCOMESLACK (FY + INDTAX)`` (REGIONALINCOME),
    the Cobb-Douglas upper level over a CDE private sub-utility, which
    integrates to ``YP = Y (bP/ETA)/D``, ``YG = Y bG/D``, ``SAVE = Y bS/D``,
    ``D = bP/ETA + bG + bS`` (PRIVCONSEXP, GOVCONSEXP, SAVING with constant
    distribution parameters), ``ETA = sum_i CONSHR INCPAR`` (UELASPRIV),
    ``PSAVE QSAVE = SAVE``, ``PGOV QGOV = YG``, ``UG POP GOVEXP0 = QGOV``
    (GOVU) and ``U = AU UP^dP UG^dG (QSAVE/(POP QSAVE0))^dS`` (UTILITY).
    ``dppriv``, ``dpgov``, ``dpsave`` scale ``bP``, ``bG``, ``bS``."""

    name: str = Field(default="RegionalHousehold")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["REG", "TRAD", "NSAV", "ENDW", "PROD", "HLEAF", "FOWN",
                              "FNODE", "IMPO", "INODE", "GNODE", "EOWN"]  # fmt: skip
        self.uses = ["PM", "QO", "PS", "PCGDS", "KB", "PPS", "QPS", "PGS", "QGS",
                     "PFS", "QFS", "PFT", "QFT", "PMES", "PFOB", "QXS", "PMS",
                     "PCIF", "PIMT", "CONSHR", "UP", "PGT", "QGT"]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        reg, trad, endw, prod = ro["reg"], ro["trad"], ro["endw"], ro["prod"]
        endws = set(ro["endws"])
        for p, dom in (("b_p", ("REG",)), ("b_g", ("REG",)), ("b_s", ("REG",)),
                       ("govexp0", ("REG",)), ("qsave0", ("REG",)),
                       ("delta", ("REG",)), ("incpar", ("TRAD", "REG"))):  # fmt: skip
            self.param(parameters, p, dom)
        dpar = self.value("dpar")
        for name in ("POP", "AU", "DPPRIV", "DPGOV", "DPSAVE", "INCOMESLACK",
                     "YP", "YG", "Y", "ETA", "PSAVE", "UG", "U"):  # fmt: skip
            self.decl(variables, sm, name, ("REG",))
        for name in ("FY", "SAVE", "QSAVE", "TPC", "TGC", "TIU", "TFU", "TOUT",
                     "TEX", "TIM", "TINC"):  # fmt: skip
            self.decl(variables, sm, name, ("REG",), lower=FREE)
        rk = {r: k for k, r in enumerate(reg)}
        doms = [leaf(i, "dom") for i in trad]
        imps = [leaf(i, "imp") for i in trad]

        def pim(m: Any, i: str, r: str) -> Any:
            return m.PIMT[IMP, pair(i, r)]

        def fy(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            rhs = sum(m.PM[e, r] * m.QO[e, r] for e in endw)
            return m.FY[r] == rhs - m.delta[r] * m.PCGDS[r] * m.KB[r]

        def tax(name: str, body: Any) -> Any:
            def rule(m: Any, idx: tuple[str, ...]) -> Any:
                (r,) = idx
                return getattr(m, name)[r] == body(m, r)

            return eq(f"e_{name.lower()}", ("REG",), rule)

        def tpc(m: Any, r: str) -> Any:
            return sum(
                (m.PPS[d, r] - m.PM[i, r]) * m.QPS[d, r]
                + (m.PPS[g, r] - pim(m, i, r)) * m.QPS[g, r]
                for i, d, g in zip(trad, doms, imps, strict=True)
            )

        def tgc(m: Any, r: str) -> Any:
            return sum(
                (m.PGS[d, r] - m.PM[i, r]) * m.QGS[d, r]
                + (m.PGS[g, r] - pim(m, i, r)) * m.QGS[g, r]
                for i, d, g in zip(trad, doms, imps, strict=True)
            )

        def tiu(m: Any, r: str) -> Any:
            return sum(
                (m.PFS[d, pair(j, r)] - m.PM[i, r]) * m.QFS[d, pair(j, r)]
                + (m.PFS[g, pair(j, r)] - pim(m, i, r)) * m.QFS[g, pair(j, r)]
                for i, d, g in zip(trad, doms, imps, strict=True)
                for j in prod
            )

        def tfu(m: Any, r: str) -> Any:
            out = 0.0
            for e in endw:
                for j in prod:
                    o = pair(j, r)
                    base = m.PMES[j, pair(e, r)] if e in endws else m.PM[e, r]
                    out = out + (m.PFT[e, o] - base) * m.QFT[e, o]
            return out

        def tout(m: Any, r: str) -> Any:
            return sum((m.PM[j, r] - m.PS[j, r]) * m.QO[j, r] for j in prod)

        def tex(m: Any, r: str) -> Any:
            return sum((m.PFOB[i, r, s] - m.PM[i, r]) * m.QXS[r, pair(i, s)]
                       for i in trad for s in reg)  # fmt: skip

        def tim(m: Any, r: str) -> Any:
            return sum((m.PMS[s, pair(i, r)] - m.PCIF[i, s, r]) * m.QXS[s, pair(i, r)]
                       for i in trad for s in reg)  # fmt: skip

        def tinc(m: Any, r: str) -> Any:
            return sum((m.PM[e, r] - m.PS[e, r]) * m.QO[e, r] for e in endw)

        def y(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            indtax = m.TPC[r] + m.TGC[r] + m.TIU[r] + m.TFU[r] + m.TOUT[r]
            indtax = indtax + m.TEX[r] + m.TIM[r]
            return m.Y[r] == m.INCOMESLACK[r] * (m.FY[r] + indtax)

        def eta(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            return m.ETA[r] == sum(m.CONSHR[r, i] * m.incpar[i, r] for i in trad)

        def parts(m: Any, r: str) -> tuple[Any, Any, Any, Any]:
            p = m.b_p[r] * m.DPPRIV[r] / m.ETA[r]
            g, s = m.b_g[r] * m.DPGOV[r], m.b_s[r] * m.DPSAVE[r]
            return p, g, s, p + g + s

        def yp(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            p, _, _, d = parts(m, r)
            return m.YP[r] * d == m.Y[r] * p

        def yg(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            _, g, _, d = parts(m, r)
            return m.YG[r] * d == m.Y[r] * g

        def save(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            _, _, s, d = parts(m, r)
            return m.SAVE[r] * d == m.Y[r] * s

        def qsave(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            return m.PSAVE[r] * m.QSAVE[r] == m.SAVE[r]

        def gov(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            return m.PGT[GOV, r] * m.QGT[GOV, r] == m.YG[r]

        def ug(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            return m.UG[r] * m.POP[r] * m.govexp0[r] == m.QGT[GOV, r]

        def u(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            k = rk[r]
            us = m.QSAVE[r] / (m.POP[r] * m.qsave0[r])
            rhs = m.AU[r] * m.UP[r] ** float(dpar[0, k]) * m.UG[r] ** float(dpar[1, k])
            return m.U[r] == rhs * us ** float(dpar[2, k])

        return [
            eq("e_fy", ("REG",), fy), tax("TPC", tpc), tax("TGC", tgc),
            tax("TIU", tiu), tax("TFU", tfu), tax("TOUT", tout), tax("TEX", tex),
            tax("TIM", tim), tax("TINC", tinc), eq("e_y", ("REG",), y),
            eq("e_eta", ("REG",), eta), eq("e_yp", ("REG",), yp),
            eq("e_yg", ("REG",), yg), eq("e_save", ("REG",), save),
            eq("e_qsave", ("REG",), qsave), eq("e_govexp", ("REG",), gov),
            eq("e_ug", ("REG",), ug), eq("e_u", ("REG",), u),
        ]  # fmt: skip


class GlobalBank(_Gtap6Block):
    """Investment (KAPSVCES, KAPRENTAL, CAPGOODS, PRCGOODS, KBEGINNING, KEND,
    RORCURRENT, ROREXPECTED, RORGLOBAL; the dataset's RDLT picks the form):
    ``KB = kbratio QO(cap)``, ``KE = (1 - delta) KB + QCGDS``,
    ``RORC = RENTAL QO(cap)/(PCGDS KB) - delta``,
    ``RORE = RORC ((KE/KB)/(KE/KB)0)^(-RORFLEX)``,
    ``RORE = RORE0 RORG CGDSLACK``. ``RORG`` is free and has no row of its
    own: the numeraire row pins the price level, and Walras' law makes
    saving equal investment (``walraslack`` is a report).

    ``rordelta=0`` (RORDELTA = 0: each region keeps its share of global net
    investment): RORGLOBAL is ``QCGDS - delta KB = NI0 GCGDS CGDSLACK``, the
    levels form of ``(REGINV qcgds - VDEP kb)/NETINV = globalcgds + cgdslack``
    (``VDEP = delta VKB`` at the base prices). ``GCGDS`` is free in RORG's place;
    GLOBALINV then makes ``rorg`` the NETINV-weighted Divisia of ``rore``, a path
    sum, so ``RORG`` is held at 1 and the report computes ``rorg``."""

    name: str = Field(default="GlobalBank")
    rordelta: int = 1  # RDLT: 1 or 0

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["REG", "NSAV", "ENDW", "PROD"]
        self.uses = ["QO", "PS"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        cap = next(e for e in ro["endw"] if e.lower() == "capital")
        (cgds,) = ro["cgds"]
        for p in ("kbratio", "delta", "ke_kb0", "rore0", "rorflex"):
            self.param(parameters, p, ("REG",))
        for name in ("PCGDS", "QCGDS", "KB", "KE", "KSVCES", "RENTAL", "RORC",
                     "RORE", "CGDSLACK"):  # fmt: skip
            self.decl(variables, sm, name, ("REG",))
        self.decl(variables, sm, "RORG", ())
        if self.rordelta not in (0, 1):
            raise ValueError(f"GlobalBank: RORDELTA {self.rordelta}, not 0 or 1")
        if self.rordelta == 0:
            self.param(parameters, "ni0", ("REG",))
            self.decl(variables, sm, "GCGDS", ())

        def rule(body: Any) -> Any:
            def r_(m: Any, idx: tuple[str, ...]) -> Any:
                return body(m, idx[0])

            return r_

        rows = {
            "e_ksvces": lambda m, r: m.KSVCES[r] == m.QO[cap, r],
            "e_rental": lambda m, r: m.RENTAL[r] == m.PS[cap, r],
            "e_pcgds": lambda m, r: m.PCGDS[r] == m.PS[cgds, r],
            "e_qcgds": lambda m, r: m.QCGDS[r] == m.QO[cgds, r],
            "e_kb": lambda m, r: m.KB[r] == m.kbratio[r] * m.QO[cap, r],
            "e_ke": lambda m, r: m.KE[r] == (1 - m.delta[r]) * m.KB[r] + m.QCGDS[r],
            "e_rorc": lambda m, r: (m.RORC[r] + m.delta[r]) * m.PCGDS[r] * m.KB[r]
            == m.RENTAL[r] * m.QO[cap, r],
            "e_rore": lambda m, r: m.RORE[r]
            == m.RORC[r] * (m.KE[r] / m.KB[r] / m.ke_kb0[r]) ** (-m.rorflex[r]),
            "e_rorg": lambda m, r: m.RORE[r] == m.rore0[r] * m.RORG * m.CGDSLACK[r],
        }
        if self.rordelta == 0:
            rows["e_rorg"] = lambda m, r: (
                m.QCGDS[r] - m.delta[r] * m.KB[r] == m.ni0[r] * m.GCGDS * m.CGDSLACK[r]
            )
        out: list[SymbolicEquation] = [
            eq(name, ("REG",), rule(body)) for name, body in rows.items()
        ]
        if self.rordelta == 0:
            out.append(eq("e_rorg_held", (), lambda m, idx: m.RORG == 1))
        return out


Divisia = Literal["tornqvist", "fisher"]


class DivisiaRows(_Gtap6Block):
    """The three Divisia rows inside the solve (design, "Divisia rows and the
    path"), each from the previous period's levels and weights, which the
    ``divisia_carry`` step writes into fixed carry cells before the solve
    (ADR-0006: the block does not know periods):

    - PRIMFACTPRWLD (the numeraire, ``pfactwld`` exogenous):
      ``ln(PFACTWLD/PFW0) = sum_{e,r} wbar ln(PM/PME0)``, ``w = PM QO/sum PM QO``;
    - PHHLDINDEX: ``ln(PPRIV/PPR0) = sum_i sbar ln(PPT/PP0)``, ``s = CONSHR``;
      REALRETURN: ``PFACTREAL PPRIV = PM`` (the unemp closure fixes a cell);
    - SAVEPRICE: ``ln(PSAVE/PSV0) = ln(PCGDS/PCG0) + sum_s wbar_s
      ln(PCGDS_s/PCG0_s) + ln(PSAVESLACK/PSS0)``,
      ``w_s = (NETINV_s - SAVE_s)/GLOBINV``.

    ``mode="tornqvist"``: ``wbar`` is the mean of the carried and the current
    weights (one trapezoid step; the recipe walks the shock in K of them).
    ``mode="fisher"``: one step from ``check`` with each row a Fisher index,
    the geometric mean of the Laspeyres (carried weights) and Paasche (current
    weights) forms; for ``psave``, whose weights sum to about 0, the forms are
    ``1 + sum w0 (x - 1)`` and ``1/(1 + sum w (1/x - 1))`` (a reported
    variant, not the default: Decision 1)."""

    name: str = Field(default="DivisiaRows")
    mode: Divisia = "tornqvist"

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["REG", "TRAD", "ENDW", "NSAV"]
        self.uses = ["PM", "QO", "PPT", "CONSHR", "PCGDS", "QCGDS", "KB", "SAVE",
                     "PSAVE"]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        ro = self.roles(sm)
        reg, trad, endw = ro["reg"], ro["trad"], ro["endw"]
        self.param(parameters, "delta", ("REG",))
        self.decl(variables, sm, "PFACTWLD", ())
        self.decl(variables, sm, "PPRIV", ("REG",))
        self.decl(variables, sm, "PFACTREAL", ("ENDW", "REG"))
        self.decl(variables, sm, "PSAVESLACK", ("REG",))
        # carried cells (fixed; written by the divisia_carry step)
        for name, dom, low in (
            ("PFW0", (), None), ("PME0", ("ENDW", "REG"), None),
            ("WE0", ("ENDW", "REG"), FREE), ("PPR0", ("REG",), None),
            ("PP0", ("REG", "TRAD"), None), ("SH0", ("REG", "TRAD"), FREE),
            ("PSV0", ("REG",), None), ("PCG0", ("REG",), None),
            ("WS0", ("REG",), FREE), ("PSS0", ("REG",), None),
        ):  # fmt: skip
            self.decl(variables, sm, name, dom, lower=low)
        fisher = self.mode == "fisher"

        def log(x: Any) -> Any:
            # looked up at call time: the family recorder swaps pyo.log
            return pyo.log(x)

        def vom(m: Any, e: str, r: str) -> Any:
            return m.PM[e, r] * m.QO[e, r]

        def numeraire(m: Any, idx: tuple[str, ...]) -> Any:
            tot = sum(vom(m, e, r) for e in endw for r in reg)
            cells = [(e, r) for e in endw for r in reg]
            lhs = log(m.PFACTWLD / m.PFW0)
            if fisher:
                lasp = sum(m.WE0[c] * m.PM[c] / m.PME0[c] for c in cells)
                paas = sum(vom(m, *c) / tot * m.PME0[c] / m.PM[c] for c in cells)
                return 2 * lhs == log(lasp) - log(paas)
            rhs = sum(0.5 * (m.WE0[c] + vom(m, *c) / tot) * log(m.PM[c] / m.PME0[c])
                      for c in cells)  # fmt: skip
            return lhs == rhs

        def ppriv(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            lhs = log(m.PPRIV[r] / m.PPR0[r])
            if fisher:
                lasp = sum(m.SH0[r, i] * m.PPT[r, i] / m.PP0[r, i] for i in trad)
                paas = sum(m.CONSHR[r, i] * m.PP0[r, i] / m.PPT[r, i] for i in trad)
                return 2 * lhs == log(lasp) - log(paas)
            rhs = sum(0.5 * (m.SH0[r, i] + m.CONSHR[r, i])
                      * log(m.PPT[r, i] / m.PP0[r, i]) for i in trad)  # fmt: skip
            return lhs == rhs

        def pfactreal(m: Any, idx: tuple[str, ...]) -> Any:
            e, r = idx
            return m.PFACTREAL[e, r] * m.PPRIV[r] == m.PM[e, r]

        def netinv(m: Any, s: str) -> Any:
            return m.PCGDS[s] * (m.QCGDS[s] - m.delta[s] * m.KB[s])

        def psave(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            glob = sum(netinv(m, s) for s in reg)
            w = {s: (netinv(m, s) - m.SAVE[s]) / glob for s in reg}
            lhs = log(m.PSAVE[r] / m.PSV0[r])
            own = log(m.PCGDS[r] / m.PCG0[r]) + log(m.PSAVESLACK[r] / m.PSS0[r])
            if fisher:
                lasp = 1 + sum(m.WS0[s] * (m.PCGDS[s] / m.PCG0[s] - 1) for s in reg)
                paas = 1 + sum(w[s] * (m.PCG0[s] / m.PCGDS[s] - 1) for s in reg)
                return lhs == own + 0.5 * (log(lasp) - log(paas))
            rhs = sum(0.5 * (m.WS0[s] + w[s]) * log(m.PCGDS[s] / m.PCG0[s])
                      for s in reg)  # fmt: skip
            return lhs == own + rhs

        return [
            eq("e_pfactwld", (), numeraire), eq("e_ppriv", ("REG",), ppriv),
            eq("e_pfactreal", ("ENDW", "REG"), pfactreal),
            eq("e_psave", ("REG",), psave),
        ]  # fmt: skip


CARRY: tuple[str, ...] = ("PFW0", "PME0", "WE0", "PPR0", "PP0", "SH0", "PSV0",
                          "PCG0", "WS0", "PSS0")  # fmt: skip


def carry_values(get: Any, reg: tuple[str, ...], trad: tuple[str, ...],
                 endw: tuple[str, ...], delta: np.ndarray) -> dict[str, dict]:  # fmt: skip
    """The carried cells from the levels of one period (``get(name, index)``):
    the levels and weights the next period's Divisia rows start from."""
    vom = {(e, r): get("PM", (e, r)) * get("QO", (e, r)) for e in endw for r in reg}
    tot = sum(vom.values())
    ni = {s: get("PCGDS", (s,)) * (get("QCGDS", (s,)) - delta[k] * get("KB", (s,)))
          for k, s in enumerate(reg)}  # fmt: skip
    glob = sum(ni.values())
    return {
        "PFW0": {(): get("PFACTWLD", ())},
        "PME0": {c: get("PM", c) for c in vom},
        "WE0": {c: v / tot for c, v in vom.items()},
        "PPR0": {(r,): get("PPRIV", (r,)) for r in reg},
        "PP0": {(r, i): get("PPT", (r, i)) for r in reg for i in trad},
        "SH0": {(r, i): get("CONSHR", (r, i)) for r in reg for i in trad},
        "PSV0": {(r,): get("PSAVE", (r,)) for r in reg},
        "PCG0": {(r,): get("PCGDS", (r,)) for r in reg},
        "WS0": {(s,): (ni[s] - get("SAVE", (s,))) / glob for s in reg},
        "PSS0": {(r,): get("PSAVESLACK", (r,)) for r in reg},
    }
