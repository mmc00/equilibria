"""GTAPCOUR's own blocks: what neither gtap6's blocks nor the shared
``Cournot`` covers (design, "gtapcour blocks").

- ``PerceivedElasticity``: the demand elasticity an oligopolist perceives,
  from GTAP's Armington structure (E_ZETA, E_DELAST). It is GTAP-specific, so
  it is not in the shared block.
- ``TaxRatio``: ``del_ttaxr`` (DTAXRATIO) in the solve, since the
  tax-replacement closures hold it fixed; gtap6 computes it after the solve.
- ``SupplyPrices``: gtap6's ``TaxWedges`` by ``@overwrite`` (ADR-0004), with
  SUPPLYPRICES ``PS AC_MARKUP = TO PM`` on oligopoly cells.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from equilibria.blocks._levels import eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.gtap6.blocks import FREE, TaxWedges, _Gtap6Block
from equilibria.templates.gtap6.calibration import IMP, pair
from equilibria.templates.gtapcour.calibration import TAXES


class PerceivedElasticity(_Gtap6Block):
    """E_ZETA: ``ZETA = sum_s [PM QXS(r,s)/(PM QO)] [PMS QXS(r,s)/(sum_k PMS
    QXS(k,s) + PM(s) QDS(s))] + [QDS/QO] [PM QDS/(PIM QIM + PM QDS)]``, the
    firm's share of each market weighted by the share of its sales there; and
    E_DELAST: ``DELAST = ESUBD + (1 - ESUBD) ZETA`` (a non-nested Armington,
    which needs ESUBD = ESUBM: the calibration checks it)."""

    name: str = Field(default="PerceivedElasticity")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["OLIG", "REG"]
        self.uses = ["PM", "QO", "QXS", "PMS", "QDS", "PIMT", "QIMT"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        sm = set_manager
        reg = self.roles(sm)["reg"]
        self.param(parameters, "esubd_olig", ("OLIG",))
        self.decl(variables, sm, "ZETA", ("OLIG", "REG"))
        self.decl(variables, sm, "DELAST", ("OLIG", "REG"))

        def zeta(m: Any, idx: tuple[str, ...]) -> Any:
            i, r = idx
            vom = m.PM[i, r] * m.QO[i, r]
            total = 0
            for s in reg:
                sold = m.PM[i, r] * m.QXS[r, pair(i, s)]
                market = (
                    sum(m.PMS[k, pair(i, s)] * m.QXS[k, pair(i, s)] for k in reg)
                    + m.PM[i, s] * m.QDS[i, s]
                )
                total += (
                    sold / vom * m.PMS[r, pair(i, s)] * m.QXS[r, pair(i, s)] / market
                )
            vdm = m.PM[i, r] * m.QDS[i, r]
            vim = m.PIMT[IMP, pair(i, r)] * m.QIMT[IMP, pair(i, r)]
            return m.ZETA[i, r] == total + vdm / vom * vdm / (vim + vdm)

        def delast(m: Any, idx: tuple[str, ...]) -> Any:
            i, r = idx
            e = m.esubd_olig[i]
            return m.DELAST[i, r] == e + (1 - e) * m.ZETA[i, r]

        return [eq("e_zeta", ("OLIG", "REG"), zeta),
                eq("e_delast", ("OLIG", "REG"), delast)]  # fmt: skip


class TaxRatio(_Gtap6Block):
    """DTAXRATIO in levels: ``TTAX = Y (R0 + DEL_TTAXR)``, ``TTAX`` the eight
    tax revenues of ``RegionalHousehold`` and ``R0`` their base ratio to
    income. ``DEL_TTAXR`` is free with ``tp`` fixed, and fixed (tax
    replacement) with ``tp`` free."""

    name: str = Field(default="TaxRatio")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["REG"]
        self.uses = [*TAXES, "Y"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        self.param(parameters, "ttaxr0", ("REG",))
        self.decl(variables, set_manager, "DEL_TTAXR", ("REG",), lower=FREE)

        def row(m: Any, idx: tuple[str, ...]) -> Any:
            (r,) = idx
            ttax = sum(getattr(m, n)[r] for n in TAXES)
            return ttax == m.Y[r] * (m.ttaxr0[r] + m.DEL_TTAXR[r])

        return [eq("e_del_ttaxr", ("REG",), row)]


class SupplyPrices(TaxWedges):
    """gtap6's ``TaxWedges`` (it keeps the name, so it replaces it) with
    SUPPLYPRICES on the cells of ``olig``: ``PS AC_MARKUP = TO PM``; the other
    cells keep NOLIGPRICES and FACTORINCPRICES, ``PS = TO PM``."""

    olig: tuple[str, ...] = Field(default=())

    def model_post_init(self, __context: Any) -> None:
        super().model_post_init(__context)
        self.uses = [*self.uses, "AC_MARKUP"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        rows = super().setup(set_manager, parameters, variables)
        olig = frozenset(self.olig)

        def ps(m: Any, idx: tuple[str, ...]) -> Any:
            n, r = idx
            if n in olig:
                return m.PS[n, r] * m.AC_MARKUP[n, r] == m.TO[n, r] * m.PM[n, r]
            return m.PS[n, r] == m.TO[n, r] * m.PM[n, r]

        return [
            eq("e_ps", ("NSAV", "REG"), ps) if r.name == "e_ps" else r for r in rows
        ]
