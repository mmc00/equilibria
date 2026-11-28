"""A two-destination CET in share and dual-price form, with the ω = +Inf branch.

The rows are MANAGE-WB's (``data/manage/gams/inc/model.inc:2660-2690``), over
the goods of ``good_set``; ``out = xs - st`` is supply less the stock change
(``stock_change``, optional):

- ``domestic_row`` (``e_xds``, :2660), for every good with a domestic share:
  ``xd = gd·out·γd^(-1-ω)·(pd/ps)^ω``; with ω = +Inf, ``ps = γd·pd``;
- ``export_row`` (``e_eds``, :2672), for every good with an export share:
  ``xe = ge·out·γe^(-1-ω)·(pe/ps)^ω``; with ω = +Inf, ``ps = γe·pe``;
- ``price_row`` (``e_ps``, :2682), for every good with a share: the dual price
  ``ps = (gd·(pd/γd)^(1+ω) + ge·(pe/γe)^(1+ω))^(1/(1+ω))``, a term per
  destination the good has; with ω = +Inf, the volume balance
  ``xs = xd + xe + st``.

A good may lack either destination (a share of 0): no row for it, one term
fewer. With ω = +Inf the share is only the flag of a destination. Each row is
written as GAMS writes it (``lhs = rhs``, or ``B = A`` for GAMS's
``0 = A - B``), so its residual is GAMS's. MANAGE's additive branch
(``addCest``) is not written.

Left out, and relied on: the ``m_dmgAgg(dmgTrd)`` factor of ``e_eds`` and ``e_ps``
(:2673, 2685) is not written, which holds only with ``ifDmg = 0`` (MANAGE's
calibration refuses anything else, ``templates/manage/calibration.py``).

Edge case: with ω = +Inf, a good in ``iAct`` but not in ``iDom`` drops ``xd`` from
``e_ps``'s volume balance, while GAMS keeps ``xd`` unconditionally (:2689). That
does not arise in GHA (``iDom = iAct``).

Ownership is MANAGE's: the block declares ``price``, ``domestic_price`` (``pd``)
and ``exports`` (``xe``), and only reads ``total``, ``domestic`` (``xd``) and
``export_price`` (``pe``), whose declarations live in other blocks.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from equilibria.blocks._levels import LEVEL_FLOOR, LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation


class CETDual(LevelBlock):
    """Domestic sales, exports and the supply price of each good."""

    name: str = Field(default="CETDual")
    good_set: str
    # names of the variables it declares
    price: str
    domestic_price: str
    exports: str
    # names of the variables it reads
    total: str
    domestic: str
    export_price: str
    stock_change: str | None = None
    # names of the parameters (over the goods)
    omega: str
    gd: str
    ge: str
    gamma_d: str
    gamma_e: str
    # the equation families (MANAGE's names)
    domestic_row: str = "e_xds"
    export_row: str = "e_eds"
    price_row: str = "e_ps"
    lower: float = LEVEL_FLOOR

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [self.good_set]
        uses = [self.total, self.domestic, self.export_price]
        self.uses = uses + ([self.stock_change] if self.stock_change else [])

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        goods = set_manager.get(self.good_set).elements
        ng = len(goods)
        gd, ge, omega = self.value(self.gd), self.value(self.ge), self.value(self.omega)
        has_d = {g: bool(gd[k]) for k, g in enumerate(goods)}
        has_e = {g: bool(ge[k]) for k, g in enumerate(goods)}
        om = {g: float(omega[k]) for k, g in enumerate(goods)}
        inf = {g: om[g] == float("inf") for g in goods}
        for g in goods:
            if (has_d[g] or has_e[g]) and not inf[g] and 1 + om[g] == 0:
                raise NotImplementedError(
                    f"CETDual {self.name}: {self.omega}({g}) = {om[g]}, the dual "
                    "price needs 1 + omega != 0"
                )

        for name in (self.gd, self.ge, self.gamma_d, self.gamma_e):
            self.param(parameters, name, (self.good_set,))
        dom = (self.good_set,)
        for name in (self.price, self.domestic_price, self.exports):
            self.var(variables, name, dom, (ng,), lower=self.lower)

        def out(m: Any, g: str) -> Any:
            xs = getattr(m, self.total)[g]
            return xs - getattr(m, self.stock_change)[g] if self.stock_change else xs

        def destination(
            share: str, gamma: str, qty: str, price: str, has: dict[str, bool]
        ) -> Any:
            def rule(m: Any, idx: tuple[str, ...]) -> Any:
                (g,) = idx
                if not has[g]:
                    return None
                ps, p = getattr(m, self.price)[g], getattr(m, price)[g]
                if inf[g]:  # 0 = γ·p - ps (model.inc:2668, 2679)
                    return ps == getattr(m, gamma)[g] * p
                w = om[g]
                rhs = (
                    getattr(m, share)[g] * out(m, g)
                    * getattr(m, gamma)[g] ** (-1 - w) * (p / ps) ** w
                )  # fmt: skip
                return rhs == getattr(m, qty)[g]  # 0 = q - rhs

            return rule

        def price(m: Any, idx: tuple[str, ...]) -> Any:
            (g,) = idx
            if not (has_d[g] or has_e[g]):
                return None
            if inf[g]:  # 0 = xs - (xd + xe + st) (model.inc:2689)
                volume = getattr(m, self.domestic)[g] if has_d[g] else 0.0
                if has_e[g]:
                    volume = volume + getattr(m, self.exports)[g]
                if self.stock_change:
                    volume = volume + getattr(m, self.stock_change)[g]
                return volume == getattr(m, self.total)[g]
            power = 1 + om[g]
            terms = []
            for has, share, p, gamma in (
                (has_d, self.gd, self.domestic_price, self.gamma_d),
                (has_e, self.ge, self.export_price, self.gamma_e),
            ):
                if has[g]:
                    ratio = getattr(m, p)[g] / getattr(m, gamma)[g]
                    terms.append(getattr(m, share)[g] * ratio**power)
            return sum(terms) ** (1 / power) == getattr(m, self.price)[g]

        return [
            eq(
                self.domestic_row,
                dom,
                destination(
                    self.gd, self.gamma_d, self.domestic, self.domestic_price, has_d
                ),
            ),
            eq(
                self.export_row,
                dom,
                destination(
                    self.ge, self.gamma_e, self.exports, self.export_price, has_e
                ),
            ),
            eq(self.price_row, dom, price),
        ]
