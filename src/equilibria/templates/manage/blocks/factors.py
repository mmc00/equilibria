"""MANAGE's factor markets (design, group I): the factor supply tree and factor
income.

``ManageFactorSupply`` writes (``data/manage/gams/inc/model.inc``):

- ``e_xfmSup`` (:2751), the supply of each nest ``fmAll`` of factor ``actFmp``
  by institution ``instTot``, one formula with five branches chosen by the
  data: the top of a mobile factor slopes up, ``atFmSup·(pfmSup/pgdpmp)^eps``
  (154); an immobile factor (``p_omegaFmp = 0``, natural resources) supplies
  each activity a share of its stock, kinked by ``ncpVUpow`` and ``sigmoid``
  (155), and its top adds them up (156); a child of a sluggish parent takes a
  CET share ``gamma·x_par·(p/p_par)^omega`` (157); a child of a perfectly
  mobile parent (``omega = inf``) gets the parent's price, at the 2014 ratio
  (158). The sticky wage (159) is not written (``p_stickyWage`` is empty).
- ``e_pfmSup`` (:2833), the parent's price: exhaustion for a perfectly mobile
  parent, the average price for an immobile one, the CET dual price otherwise;
  ``e_pfmSupD`` (:2877), the dual price of an additive CET parent.
- ``e_xfacFp`` (:2736), an activity's factor demand equals the supply to it;
  ``e_pxfac_preTax`` (:3116), the factor price with its tax; ``e_facty``
  (:1592), ``e_kapy`` (:1598) and ``e_unemp`` (:3578).

An activity node of the tree (``fma``) has no price of its own: GAMS's macro
``m_pfmSup`` (:2730) reads its pre-tax factor price ``pxfac_preTax``.

Why not ``CESTree``: the CET shares (157) and the non-additive dual (161) are a
CES tree with ``sigma = -omega``, but the rest is not: the top is a supply curve
and not a fixed total, a perfectly mobile parent writes price-equality rows at
2014 ratios and its own exhaustion row, an immobile factor has a kinked supply
of its own, the additive dual is a second price with its own row, a leaf's
price is another block's variable, and each branch scales its row by a different
variable. Each would be a special case inside the shared block.

``xfac`` and ``pxfac`` are the production tree's; ``atFmSup`` (group H),
``pgdpmp`` (group J), ``pop`` (demography) and the factor tax ``tFac``
(government) are other groups'. ``m_dmgAgg`` is 1 (``ifDmg = 0``) and the
short-run intensive margin of ``e_xfacFp`` is off (``isShortRun = 0``):
``calibration`` checks both. ``e_pxfac_preTax`` has the emission tax only with an
emission target (``hasEmit``). The vintage ``vf`` is dropped, as ``v`` (one vintage).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.blocks.base import Block
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import factor_use
from equilibria.templates.manage.blocks.production import FREE
from equilibria.templates.manage.calibration import Calibration
from equilibria.templates.manage.intrinsics import ncp_vu_pow_expr, sigmoid_expr

FACTOR_FAMILIES: tuple[str, ...] = (
    "e_pxfac_preTax", "e_xfacFp", "e_xfmSup", "e_pfmSup", "e_pfmSupD",
    "e_facty", "e_kapy", "e_unemp",
)  # fmt: skip

# the constants of e_xfmSup's immobile branch (model.inc:2775)
KINK_PRICE, KINK_SLOPE, KINK_FLOOR, KINK_SCALE, KINK_MU = 0.75, 25, 1e-4, 10, 1e-7


class ManageFactorSupply(LevelBlock):
    """The factor supply tree, factor prices and factor income."""

    name: str = Field(default="ManageFactorSupply")
    # the institution total of instTot and the working-age cohort of pop
    total: str = "sumInst"
    working_age: str = "P1564"

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "fmAll", "actFmp", "actFp", "instTot", "inst", "fpNest", "a", "cohorts",
        ]  # fmt: skip
        self.uses = ["xfac", "pxfac", "atFmSup", "pgdpmp", "pop", "tFac"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        n = {s: len(v) for s, v in el.items()}
        pos = {s: {e: k for k, e in enumerate(v)} for s, v in el.items()}

        def members(name: str, *sets: str) -> set[tuple[str, ...]]:
            arr = self.value(name)
            return {
                tuple(el[s][i] for s, i in zip(sets, p, strict=True))
                for p in zip(*np.nonzero(arr), strict=True)
            }

        def one(name: str, s: str) -> set[str]:
            return {e for (e,) in members(name, s)}

        nest_fmp = members("fmNestFmp", "fmAll", "actFmp")
        nesting = members("fmNesting", "fmAll", "fmAll", "actFmp")
        parents: dict[tuple[str, str], list[str]] = {}
        children: dict[tuple[str, str], list[str]] = {}
        for c, q, f in sorted(nesting):
            parents.setdefault((c, f), []).append(q)
            children.setdefault((q, f), []).append(c)
        fm_par, fma = one("fmPar", "fmAll"), one("fmA", "fmAll")
        additive = one("isAdditiveCet", "fmAll")
        flag = members("flagXfac", "fpNest", "a")
        fp_nodes = set(el["actFp"])
        cap, labour = one("cap", "fpNest") & fp_nodes, one("l", "fpNest")
        omega = dict(zip(el["fmAll"], self.value("p_omegaFmp"), strict=True))
        eps = dict(zip(el["fmAll"], self.value("p_epsFmp"), strict=True))
        gamma = self.value("p_gammaFmp")
        # instTot rows for a factor some institution owns a share of
        # (model.inc:2753-2754): sum(inst, p_chiFac(inst, actFp)) ne 0
        owned = {f for _i, f in members("p_chiFac", "inst", "actFmp")}
        x_t0, p_t0 = self.value("xfmSup_t0"), self.value("pfmSup_t0")
        pd_t0 = self.value("pfmSupD_t0")

        # the emission tax on the use of a factor, only with an emission target
        emission_rates: dict[tuple[str, str], list[tuple[str, float]]] = {}
        if float(self.value("hasEmit")):
            em = set_manager.get("em").elements
            rate_fac = self.value("p_rhoEmiFac") * self.value("p_phiEmiFac")
            for e, f, a in zip(*np.nonzero(rate_fac), strict=True):
                emission_rates.setdefault((el["actFp"][f], el["a"][a]), []).append(
                    (em[e], float(rate_fac[e, f, a]))
                )

        def at(arr: np.ndarray, node: str, f: str, i: str) -> float:
            return float(arr[pos["fmAll"][node], pos["actFmp"][f], pos["instTot"][i]])

        for name, dom in (
            ("p_omegaFmp", ("fmAll",)),
            ("p_epsFmp", ("fmAll",)),
            ("p_epsFmA", ("fmAll", "actFmp")),
            ("p_gammaFmp", ("fmAll", "actFmp", "instTot")),
            ("pfmSup_t0", ("fmAll", "actFmp", "instTot")),
        ):
            self.param(parameters, name, dom)
        tree = ("fmAll", "actFmp", "instTot")
        shape = tuple(n[s] for s in tree)
        for var in ("xfmSup", "pfmSup", "pfmSupD"):
            self.var(variables, var, tree, shape, lower=FREE)
        if float(self.value("ifVint")) != 0:
            # with old and new capital no row sets the capital rent of an activity here:
            # it is pxfac_preTax of each one (ManageVintages)
            price = variables["pfmSup"]
            rows = [pos["fmAll"][a] for a in el["a"] if a in pos["fmAll"]]
            held = np.ix_(rows, [pos["actFmp"][c] for c in cap])
            for side in ("lower", "upper"):
                bound = np.array(np.broadcast_to(getattr(price, side), shape))
                bound[held] = price.value[held]
                setattr(price, side, bound)
        self.var(
            variables, "pxfac_preTax", ("actFp", "a"), (n["actFp"], n["a"]), lower=FREE
        )
        self.var(variables, "facty", ("actFp",), (n["actFp"],), lower=FREE)
        self.var(variables, "kapy", (), (), lower=FREE)
        self.var(variables, "unemp", (), (), lower=FREE)

        def m_pfmsup(m: Any, node: str, f: str, i: str) -> Any:
            """``m_pfmSup`` (:2730): an activity's pre-tax factor price."""
            return m.pxfac_preTax[f, node] if node in fma else m.pfmSup[node, f, i]

        def parent_price(m: Any, q: str, f: str, i: str) -> Any:
            return m.pfmSupD[q, f, i] if q in additive else m.pfmSup[q, f, i]

        def xfmsup(m: Any, idx: tuple[str, ...]) -> Any:
            node, f, i = idx
            if (node, f) not in nest_fmp or at(x_t0, node, f, i) == 0:
                return None
            if i == self.total and f not in owned:
                return None
            top, om = node == f, omega[f]
            pars = parents.get((node, f), [])
            body: Any = 0
            if any(omega[q] != math.inf for q in pars) or top:
                body = m.xfmSup[node, f, i]
                if top and om != 0:  # (154)
                    body -= (
                        m.atFmSup[node, i]
                        * (m.pfmSup[node, f, i] / m.pgdpmp) ** m.p_epsFmp[f]
                    )
                g = at(gamma, node, f, i)
                if om == 0 and g != 0:  # (155)
                    rel = m_pfmsup(m, node, f, i) / m.pgdpmp
                    kink = (
                        sigmoid_expr((rel - KINK_PRICE) * KINK_SLOPE) - KINK_FLOOR
                    ) * KINK_SCALE
                    body -= (
                        m.atFmSup[f, i]
                        * m.p_gammaFmp[node, f, i]
                        * ncp_vu_pow_expr(kink, rel ** m.p_epsFmA[node, f], KINK_MU)
                    )
                if om == 0 and top:  # (156)
                    body -= sum(
                        m.xfmSup[c, f, i]
                        for c in children.get((f, f), [])
                        if (c, f) in nest_fmp and c in fma
                    )
                if not top and om != 0 and g != 0:  # (157)
                    body -= sum(
                        m.p_gammaFmp[node, f, i]
                        * m.xfmSup[q, f, i]
                        * (m_pfmsup(m, node, f, i) / parent_price(m, q, f, i))
                        ** omega[q]
                        for q in pars
                    )
            mobile = any(omega[q] == math.inf for q in pars)
            if mobile and not top and at(p_t0, node, f, i) != 0:  # (158)
                body += m_pfmsup(m, node, f, i) - sum(
                    m.pfmSup[q, f, i] * m.pfmSup_t0[node, f, i] / m.pfmSup_t0[q, f, i]
                    for q in pars
                    if at(gamma, node, f, i) != 0
                )
            return -body == 0  # GAMS: 0 =E= body

        def pfmsup(m: Any, idx: tuple[str, ...]) -> Any:
            q, f, i = idx
            if q not in fm_par or (q, f) not in nest_fmp or at(p_t0, q, f, i) == 0:
                return None
            if f in owned and i != self.total:
                return None
            om = omega[q]
            kids = children.get((q, f), [])
            if om == math.inf:  # (156): the children exhaust the parent
                body = m.xfmSup[q, f, i] - sum(
                    m.xfmSup[c, f, i]
                    for c in kids
                    if at(x_t0, c, f, i) != 0 and (c, f) in nest_fmp
                )
            elif om == 0:  # (160): the average price of the children
                body = (
                    m.pfmSup[q, f, i]
                    - sum(
                        m_pfmsup(m, c, f, i) * m.xfmSup[c, f, i]
                        for c in kids
                        if (c, f) in nest_fmp and at(gamma, c, f, i) != 0
                    )
                    / m.xfmSup[q, f, i]
                )
            else:  # (161)-(162): the CET dual price
                power = (0 if q in additive else 1) + om
                body = parent_price(m, q, f, i) - sum(
                    m.p_gammaFmp[c, f, i] * m_pfmsup(m, c, f, i) ** power
                    for c in kids
                    if at(gamma, c, f, i) != 0
                ) ** (1 / power)
            return -body == 0  # GAMS: 0 =E= body

        def pfmsupd(m: Any, idx: tuple[str, ...]) -> Any:
            q, f, i = idx  # (163)
            if q not in additive or q not in fm_par or (q, f) not in nest_fmp:
                return None
            if at(pd_t0, q, f, i) == 0 or (f in owned and i != self.total):
                return None
            om = omega[q]
            return m.pfmSup[q, f, i] == sum(
                m.p_gammaFmp[c, f, i] * m_pfmsup(m, c, f, i) ** (om + 1)
                for c in children.get((q, f), [])
                if at(gamma, c, f, i) != 0
            ) * m.pfmSupD[q, f, i] ** (-om)

        use = factor_use(self)

        def xfacfp(m: Any, idx: tuple[str, ...]) -> Any:
            f, a = idx  # flagXFac(actFp, a, old) with (a, actFp) in fmNestFmp
            if (f, a) not in flag or a not in fma or (a, f) not in nest_fmp:
                return None
            supply = (
                m.xfmSup[a, f, self.total] if at(x_t0, a, f, self.total) != 0 else 0
            )
            return use(m, f, a) == supply

        def pxfac_pretax(m: Any, idx: tuple[str, ...]) -> Any:
            f, a = idx
            if (f, a) not in flag:
                return None
            taxed = m.pxfac_preTax[f, a] * (1 + m.tFac[a, f])
            for e, rate in emission_rates.get((f, a), ()):  # model.inc:3124
                taxed = taxed + m.tEmi[e, a] * m.emical * m.chiEmiFac[e, f, a] * rate
            return m.pxfac[f, a] == taxed

        def facty(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx
            return m.facty[f] == sum(
                m.pxfac_preTax[f, a] * use(m, f, a) for a in el["a"] if (f, a) in flag
            )

        def kapy(m: Any, idx: tuple[str, ...]) -> Any:
            return m.kapy == sum(m.facty[f] for f in el["actFp"] if f in cap)

        def unemp(m: Any, idx: tuple[str, ...]) -> Any:
            employed = sum(
                m.xfmSup[f, f, self.total] for f in el["actFmp"] if f in labour
            )
            return m.unemp == m.pop[self.working_age] - employed

        return [
            eq("e_pxfac_preTax", ("actFp", "a"), pxfac_pretax),
            eq("e_xfacFp", ("actFp", "a"), xfacfp),
            eq("e_xfmSup", tree, xfmsup),
            eq("e_pfmSup", tree, pfmsup),
            eq("e_pfmSupD", tree, pfmsupd),
            eq("e_facty", ("actFp",), facty),
            eq("e_kapy", (), kapy),
            eq("e_unemp", (), unemp),
        ]


def factor_group(cal: Calibration) -> tuple[Block, ...]:
    """The block of group I, from the calibration."""
    inputs = cal.block_inputs()
    return (ManageFactorSupply(values=inputs["values"], start=inputs["start"]),)
