"""SIMPLE's model-specific blocks: what no shared block covers (design,
"Equation by equation"). Each row names its TABLO equation.

The tree (``CESTree``) declares ``XT``, ``PT`` and ``LAM`` over (NODE, LOCUSR);
``XT('out', i)`` is the industry output ``z(i)``, ``PT('out', l)`` the price
index ``ptot(l)``, ``PT(f, i)`` the factor price ``pfac(f,i)``.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.horridge_simple.calibration import TOP, leaf

HOU = "Hou"  # E_pfac: wages follow ptot("hou")


def _n(set_manager: Any, name: str) -> int:
    return len(set_manager.get(name).elements)


class AgentPrices(LevelBlock):
    """``PA(c.s,u) = P(c.s)`` (every agent pays the same price for each source;
    no agent-specific markup, taxes, or margins)."""

    name: str = Field(default="AgentPrices")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["CS", "LOCUSR"]
        self.uses = ["P"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        ncs, nu = _n(set_manager, "CS"), _n(set_manager, "LOCUSR")
        self.var(variables, "PA", ("CS", "LOCUSR"), (ncs, nu))

        def pa(m: Any, idx: tuple[str, ...]) -> Any:
            g, u = idx
            return m.PA[g, u] == m.P[g]

        return [eq("e_pa", ("CS", "LOCUSR"), pa)]


class SourcePrices(LevelBlock):
    """``P(c.dom) = PT('out', c)`` (E_pA: the industry's unit cost is its
    commodity's domestic price; SEC = COM = IND) and ``P(c.imp) = PFIMP(c)*PHI``
    (E_pB)."""

    name: str = Field(default="SourcePrices")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["COM", "CS", "NODE", "LOCUSR"]
        self.uses = ["PT"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        self.var(variables, "P", ("CS",), (_n(set_manager, "CS"),))
        self.var(variables, "PFIMP", ("COM",), (_n(set_manager, "COM"),))
        self.var(variables, "PHI", (), ())

        def pdom(m: Any, idx: tuple[str, ...]) -> Any:
            (c,) = idx
            return m.P[leaf(c, "dom")] == m.PT[TOP, c]

        def pimp(m: Any, idx: tuple[str, ...]) -> Any:
            (c,) = idx
            return m.P[leaf(c, "imp")] == m.PFIMP[c] * m.PHI

        return [eq("e_pdom", ("COM",), pdom), eq("e_pimp", ("COM",), pimp)]


class ExportDemand(LevelBlock):
    """``XEXP(c) = xexp0(c)*FQEXP(c)*(P(c.dom)/PHI)^(-eta_exp)`` (E_xexp: a
    quantity shift of a constant-elasticity foreign demand curve)."""

    name: str = Field(default="ExportDemand")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["COM", "CS"]
        self.uses = ["P", "PHI"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        nc = _n(set_manager, "COM")
        self.param(parameters, "xexp0", ("COM",))
        self.param(parameters, "eta_exp", ())
        self.var(variables, "XEXP", ("COM",), (nc,))
        self.var(variables, "FQEXP", ("COM",), (nc,))

        def xexp(m: Any, idx: tuple[str, ...]) -> Any:
            (c,) = idx
            ratio = m.P[leaf(c, "dom")] / m.PHI
            return m.XEXP[c] == m.xexp0[c] * m.FQEXP[c] * ratio ** (-m.eta_exp)

        return [eq("e_xexp", ("COM",), xexp)]


class GoodsMarkets(LevelBlock):
    """``XDEM(c.s) = sum_u X(c.s,u) + [s = dom]*XEXP(c)`` (E_xdem) and
    ``XT('out', i) = XDEM(i.dom)`` (E_z). Declares the source demands ``X``,
    whose rows are the tree's leaf rows."""

    name: str = Field(default="GoodsMarkets")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["CS", "LOCUSR", "IND", "NODE"]
        self.uses = ["XEXP", "XT"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        ncs, nu = _n(set_manager, "CS"), _n(set_manager, "LOCUSR")
        users = set_manager.get("LOCUSR").elements
        self.var(variables, "XDEM", ("CS",), (ncs,))
        self.var(variables, "X", ("CS", "LOCUSR"), (ncs, nu))

        def xdem(m: Any, idx: tuple[str, ...]) -> Any:
            (g,) = idx
            com, src = g.rsplit(".", 1)
            rhs = sum(m.X[g, u] for u in users)
            if src == "dom":
                rhs = rhs + m.XEXP[com]
            return m.XDEM[g] == rhs

        def z(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            return m.XT[TOP, i] == m.XDEM[leaf(i, "dom")]

        return [eq("e_xdem", ("CS",), xdem), eq("e_z", ("IND",), z)]


class FactorMarkets(LevelBlock):
    """``XFAC_I(f) = sum_i XT(f,i)`` (E_ffac_i, exact while every industry pays
    the same factor price: no ``ffac(f,i)`` shock), ``PT(f,i) =
    PT('out','Hou')*FFAC(f,i)*FFAC_I(f)`` (E_pfac) and ``LAM(f,i)*AFAC(f,i) = 1``
    (the tree's shifter is the reciprocal of the factor-using index ``afac``)."""

    name: str = Field(default="FactorMarkets")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["FAC", "IND", "NODE", "LOCUSR"]
        self.uses = ["XT", "PT", "LAM"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        nf, ni = _n(set_manager, "FAC"), _n(set_manager, "IND")
        inds = set_manager.get("IND").elements
        self.var(variables, "XFAC_I", ("FAC",), (nf,))
        self.var(variables, "FFAC_I", ("FAC",), (nf,))
        self.var(variables, "FFAC", ("FAC", "IND"), (nf, ni))
        self.var(variables, "AFAC", ("FAC", "IND"), (nf, ni))

        def xfac_i(m: Any, idx: tuple[str, ...]) -> Any:
            (f,) = idx
            return m.XFAC_I[f] == sum(m.XT[f, i] for i in inds)

        def pfac(m: Any, idx: tuple[str, ...]) -> Any:
            f, i = idx
            return m.PT[f, i] == m.PT[TOP, HOU] * m.FFAC[f, i] * m.FFAC_I[f]

        def lam(m: Any, idx: tuple[str, ...]) -> Any:
            f, i = idx
            return m.LAM[f, i] * m.AFAC[f, i] == 1

        return [
            eq("e_xfac_i", ("FAC",), xfac_i),
            eq("e_pfac", ("FAC", "IND"), pfac),
            eq("e_lam", ("FAC", "IND"), lam),
        ]


class Absorption(LevelBlock):
    """``WTOT(l) = FTOT(l)*GDPINC`` (E_wtot) and ``PT('out',l)*XT('out',l) =
    WTOT(l)`` (E_xtot: the Cobb-Douglas top's budget)."""

    name: str = Field(default="Absorption")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["LOCFIN", "NODE", "LOCUSR"]
        self.uses = ["GDPINC", "PT", "XT"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        nl = _n(set_manager, "LOCFIN")
        self.var(variables, "WTOT", ("LOCFIN",), (nl,))
        self.var(variables, "FTOT", ("LOCFIN",), (nl,))

        def wtot(m: Any, idx: tuple[str, ...]) -> Any:
            (u,) = idx
            return m.WTOT[u] == m.FTOT[u] * m.GDPINC

        def xtot(m: Any, idx: tuple[str, ...]) -> Any:
            (u,) = idx
            return m.PT[TOP, u] * m.XT[TOP, u] == m.WTOT[u]

        return [eq("e_wtot", ("LOCFIN",), wtot), eq("e_xtot", ("LOCFIN",), xtot)]


class NumeraireExchangeRate(LevelBlock):
    """``PHI = 1`` (the exchange rate is the numeraire, normalized to 1 at base)."""

    name: str = Field(default="NumeraireExchangeRate")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = []
        self.uses = ["PHI"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        def phi_numeraire(m: Any, idx: tuple[str, ...]) -> Any:
            return m.PHI == 1

        return [eq("e_phi", (), phi_numeraire)]


class NationalAccounts(LevelBlock):
    """``GDPINC = sum PT(f,i)*XT(f,i)`` (E_wgdpinc), ``GDPEXP = sum WTOT +
    sum P(c.dom)*XEXP - sum P(c.imp)*XDEM(c.imp)`` (E_wgdpexp) and ``BTOGDP =
    (exports - imports)/GDPINC`` (E_delB: ``delB`` is its ordinary change)."""

    name: str = Field(default="NationalAccounts")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["FAC", "IND", "COM", "LOCFIN", "NODE", "LOCUSR", "CS"]
        self.uses = ["PT", "XT", "WTOT", "P", "XEXP", "XDEM"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        facs = set_manager.get("FAC").elements
        inds = set_manager.get("IND").elements
        coms = set_manager.get("COM").elements
        locfin = set_manager.get("LOCFIN").elements
        self.var(variables, "GDPINC", (), ())
        self.var(variables, "GDPEXP", (), ())
        self.var(variables, "BTOGDP", (), (), lower=float("-inf"))

        def exports(m: Any) -> Any:
            return sum(m.P[leaf(c, "dom")] * m.XEXP[c] for c in coms)

        def imports(m: Any) -> Any:
            return sum(m.P[leaf(c, "imp")] * m.XDEM[leaf(c, "imp")] for c in coms)

        def wgdpinc(m: Any, idx: tuple[str, ...]) -> Any:
            return sum(m.PT[f, i] * m.XT[f, i] for f in facs for i in inds) == m.GDPINC

        def wgdpexp(m: Any, idx: tuple[str, ...]) -> Any:
            absorption = sum(m.WTOT[u] for u in locfin)
            return absorption + exports(m) - imports(m) == m.GDPEXP

        def delb(m: Any, idx: tuple[str, ...]) -> Any:
            return exports(m) - imports(m) == m.BTOGDP * m.GDPINC

        return [
            eq("e_wgdpinc", (), wgdpinc),
            eq("e_wgdpexp", (), wgdpexp),
            eq("e_delb", (), delb),
        ]
