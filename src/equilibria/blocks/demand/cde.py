"""CDE household demand over bundles, in MANAGE-WB's rows.

The form is GTAP's CDE (``blocks/gtap/demand_utility.py``: ``eq_zcons``,
``eq_xcshr``, ``eq_uh``), split as MANAGE-WB writes it
(``data/manage/gams/inc/model.inc:2216-2257``), for the (owner, bundle) cells of
``cells`` whose owner is a household:

- ``e_<term>(h,k)`` (``e_cdeInt``, :2216):
  ``term = α·b·u^(e·b)·p^b·(y/pop)^(-b)``;
- ``e_<scale>(h)`` (``e_consScale``, :2228): ``scale = Σ_k term``;
- ``e_<quantity>h(h,k)`` (``e_xakh``, :2238): ``q = y/p·term/scale``, the
  Marshallian demand at the budget share ``term/scale``;
- ``e_<utility>(h)`` (``e_uh``, :2244): ``1 = Σ_k term/b``, utility implicit;
- ``e_<money_metric>(h)`` (``e_mmuh``, :2249):
  ``1 = Σ_k α·u^(e·b)/(mmu/pop)^b``, the income that buys ``u`` at unit prices;
- ``e_<share>(o,k)`` (``e_xakShr``, :2256), for every owner of a cell, not only
  households: ``share = p·q/y``.

``b`` and ``e`` (MANAGE's ``bh``, ``eh``, fixed variables) and ``α`` are
parameters. The block reads the quantity, price, income and population through
``uses``; the quantity row is its own, the quantity variable is the tree's.
Each row is written as GAMS writes it (``lhs = rhs``), so its residual is GAMS's.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LEVEL_FLOOR, LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation


class CDEDemand(LevelBlock):
    """CDE demand of the households of ``household_set`` over bundles."""

    name: str = Field(default="CDEDemand")
    # sets: every owner of a bundle (households and others), the households
    # (a subset), the bundles
    owner_set: str
    household_set: str
    bundle_set: str
    # 0/1 over (owner, bundle): the cells with a demand
    cells: str
    # parameters: alpha over (owner, bundle); b and e over (household, bundle)
    alpha: str = "p_akf"
    b: str = "bh"
    e: str = "eh"
    # read
    quantity: str = "xak"
    price: str = "pxak"
    income: str = "yf"
    population: str = "hpop"
    # declared
    term: str = "cdeInt"
    scale: str = "consScale"
    utility: str = "uh"
    money_metric: str = "mmuh"
    share: str = "xakShr"
    lower: float = LEVEL_FLOOR

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [self.owner_set, self.household_set, self.bundle_set]
        self.uses = [self.quantity, self.price, self.income, self.population]

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        owners = set_manager.get(self.owner_set).elements
        households = set_manager.get(self.household_set).elements
        bundles = set_manager.get(self.bundle_set).elements
        stray = sorted(set(households) - set(owners))
        if stray:
            raise ValueError(f"CDEDemand {self.name}: households {stray} not owners")
        no, nh, nk = len(owners), len(households), len(bundles)
        cells = self.value(self.cells)
        for name, want in ((self.cells, (no, nk)), (self.alpha, (no, nk)),
                           (self.b, (nh, nk)), (self.e, (nh, nk))):  # fmt: skip
            got = self.value(name).shape
            if got != want:
                raise ValueError(
                    f"CDEDemand {self.name}: {name} is {got}, the sets give {want}"
                )
        live = {
            (owners[i], bundles[j]) for i, j in zip(*np.nonzero(cells), strict=True)
        }
        mine = {h: [k for k in bundles if (h, k) in live] for h in households}

        own, hh = (
            (self.owner_set, self.bundle_set),
            (self.household_set, self.bundle_set),
        )
        self.param(parameters, self.alpha, own)
        self.param(parameters, self.b, hh)
        self.param(parameters, self.e, hh)
        self.var(variables, self.term, hh, (nh, nk), lower=self.lower)
        self.var(variables, self.share, own, (no, nk), lower=self.lower)
        for name in (self.scale, self.utility, self.money_metric):
            self.var(variables, name, (self.household_set,), (nh,), lower=self.lower)

        def g(m: Any, name: str) -> Any:
            return getattr(m, name)

        def term(m: Any, idx: tuple[str, ...]) -> Any:
            h, k = idx
            if (h, k) not in live:
                return None
            b = g(m, self.b)[h, k]
            rhs = (
                g(m, self.alpha)[h, k] * b
                * g(m, self.utility)[h] ** (g(m, self.e)[h, k] * b)
                * g(m, self.price)[h, k] ** b
                * (g(m, self.income)[h] / g(m, self.population)[h]) ** (-b)
            )  # fmt: skip
            return g(m, self.term)[h, k] == rhs

        def scale(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            if not mine[h]:
                return None
            return g(m, self.scale)[h] == sum(g(m, self.term)[h, k] for k in mine[h])

        def demand(m: Any, idx: tuple[str, ...]) -> Any:
            h, k = idx
            if (h, k) not in live:
                return None
            rhs = (
                g(m, self.income)[h] / g(m, self.price)[h, k]
                * g(m, self.term)[h, k] / g(m, self.scale)[h]
            )  # fmt: skip
            return g(m, self.quantity)[h, k] == rhs

        def utility(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            if not mine[h]:
                return None
            total = sum(g(m, self.term)[h, k] / g(m, self.b)[h, k] for k in mine[h])
            return 1 - total == 0  # 1 =e= Σ (GAMS's sign)

        def money_metric(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            if not mine[h]:
                return None
            per_head = g(m, self.money_metric)[h] / g(m, self.population)[h]
            total = sum(
                g(m, self.alpha)[h, k]
                * g(m, self.utility)[h] ** (g(m, self.e)[h, k] * g(m, self.b)[h, k])
                / per_head ** g(m, self.b)[h, k]
                for k in mine[h]
            )
            return 1 - total == 0

        def share(m: Any, idx: tuple[str, ...]) -> Any:
            o, k = idx
            if (o, k) not in live:
                return None
            rhs = (
                g(m, self.price)[o, k]
                * g(m, self.quantity)[o, k]
                / g(m, self.income)[o]
            )
            return g(m, self.share)[o, k] == rhs

        return [
            eq(f"e_{self.term}", hh, term),
            eq(f"e_{self.scale}", (self.household_set,), scale),
            eq(f"e_{self.quantity}h", hh, demand),
            eq(f"e_{self.utility}", (self.household_set,), utility),
            eq(f"e_{self.money_metric}", (self.household_set,), money_metric),
            eq(f"e_{self.share}", own, share),
        ]
