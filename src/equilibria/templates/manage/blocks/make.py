"""MANAGE's make matrix (design, group B): activity output to commodities.

``ManageMake`` writes (``data/manage/gams/inc/model.inc``):

- ``e_x(a,i)`` (:1528), on the cells of ``p_ap``: with ``p_omegaP(a)`` = +Inf,
  every output of an activity sells at its producer price,
  ``0 = p/p.l(t0) - pp``;
- ``e_xp(a)`` (:1534), on ``aact``: with ``p_omegaP`` = +Inf, output is the sum
  of its products, ``0 = xp - Σ x·chiP``;
- ``e_p(a,i)`` (:1544), on the cells of ``p_as``: with ``p_sigmaS(i)`` = +Inf,
  each activity sells good i at its supply price,
  ``0 = p·chiP - γP·ps·p_chiPs``;
- ``e_xs(i)`` (:1557), on ``iact``: with ``p_sigmaS`` = +Inf, supply is the sum
  over activities, ``0 = xs - Σ x``;
- ``e_ElecMix(aElec,iElec)`` (:1581), on the cells of ``p_ap``: an activity's
  share of electricity output (reporting).

In GHA ``p_omegaP`` and ``p_sigmaS`` are +Inf on every row (design, group B),
so only these linear branches are written; a finite elasticity on a cell with a
row raises ``NotImplementedError`` naming the cell. The additive branch
(``addCest``, ``e_pInd``) is empty in GHA (``calibration._check_switches``).
Each row is written as GAMS writes it: ``0 = A - B`` as ``B == A``, so its
residual is GAMS's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation

# every column of MANAGE's 2015 solve is free (gha2015_scalar.gms: FX 0, no bounds)
FREE = -float("inf")
INF = float("inf")

MAKE_FAMILIES: tuple[str, ...] = ("e_x", "e_xp", "e_p", "e_xs", "e_ElecMix")


class ManageMake(LevelBlock):
    """The make matrix: activity output ``xp`` to products ``x`` and supply ``xs``."""

    name: str = Field(default="ManageMake")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["a", "i"]
        self.uses = ["pp", "ps"]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        acts = set_manager.get("a").elements
        goods = set_manager.get("i").elements
        na, ni = len(acts), len(goods)

        def cells(name: str) -> set[tuple[str, str]]:
            arr = self.value(name)
            return {(acts[a], goods[i]) for a, i in zip(*np.nonzero(arr), strict=True)}

        def members(name: str, elements: tuple[str, ...]) -> set[str]:
            return {elements[k] for k in np.nonzero(self.value(name))[0]}

        p_ap, p_as = cells("p_ap"), cells("p_as")
        aact = members("aact", acts)
        iact = members("iAct", goods)
        elec = {(a, i) for a, i in p_ap if a in members("aElec", acts)}
        elec = {(a, i) for a, i in elec if i in members("iElec", goods)}
        omega_p = dict(zip(acts, self.value("p_omegaP"), strict=True))
        sigma_s = dict(zip(goods, self.value("p_sigmaS"), strict=True))
        rows_a = {a for a, _ in p_ap} | aact
        for a in sorted(rows_a):
            if omega_p[a] != INF:
                raise NotImplementedError(
                    f"ManageMake: p_omegaP({a}) = {omega_p[a]}; only +Inf is written"
                )
        for i in sorted({i for _, i in p_as} | iact):
            if sigma_s[i] != INF:
                raise NotImplementedError(
                    f"ManageMake: p_sigmaS({i}) = {sigma_s[i]}; only +Inf is written"
                )
        sellers: dict[str, list[str]] = {}
        for a, i in sorted(p_as):
            sellers.setdefault(i, []).append(a)
        products: dict[str, list[str]] = {}
        for a, i in sorted(p_ap):
            products.setdefault(a, []).append(i)

        self.param(parameters, "p_t0", ("a", "i"))
        self.param(parameters, "p_gammaP", ("a", "i"))
        self.param(parameters, "p_chiPs", ("i",))
        for name in ("x", "p", "chiP", "ElecMix"):
            self.var(variables, name, ("a", "i"), (na, ni), lower=FREE)
        self.var(variables, "xp", ("a",), (na,), lower=FREE)
        self.var(variables, "xs", ("i",), (ni,), lower=FREE)

        def x(m: Any, idx: tuple[str, ...]) -> Any:
            a, i = idx
            if (a, i) not in p_ap:
                return None
            return m.pp[a] == m.p[a, i] / m.p_t0[a, i]

        def xp(m: Any, idx: tuple[str, ...]) -> Any:
            (a,) = idx
            if a not in aact:
                return None
            return sum(m.x[a, i] * m.chiP[a, i] for i in products.get(a, ())) == m.xp[a]

        def p(m: Any, idx: tuple[str, ...]) -> Any:
            a, i = idx
            if (a, i) not in p_as:
                return None
            return m.p_gammaP[a, i] * m.ps[i] * m.p_chiPs[i] == m.p[a, i] * m.chiP[a, i]

        def xs(m: Any, idx: tuple[str, ...]) -> Any:
            (i,) = idx
            if i not in iact:
                return None
            return sum(m.x[a, i] for a in sellers.get(i, ())) == m.xs[i]

        def elec_mix(m: Any, idx: tuple[str, ...]) -> Any:
            a, i = idx
            if (a, i) not in elec:
                return None
            total = sum(m.x[b, i] for b, j in sorted(elec) if j == i)
            return m.ElecMix[a, i] == m.x[a, i] / total

        return [
            eq("e_x", ("a", "i"), x),
            eq("e_xp", ("a",), xp),
            eq("e_p", ("a", "i"), p),
            eq("e_xs", ("i",), xs),
            eq("e_ElecMix", ("a", "i"), elec_mix),
        ]
