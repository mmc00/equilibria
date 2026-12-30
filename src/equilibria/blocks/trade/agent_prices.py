"""Agent prices: an ad valorem rate by (good, agent) over a common price.

The row is MANAGE-WB's ``e_paf`` (``data/manage/gams/inc/model.inc:2644-2649``),
``paf(i,aa) = (1 + tPaf(i,aa))·pa(i)``, over the (good, agent) cells of
``cells`` (MANAGE: the cells of the SAM). The rate is a variable the block
declares, named by ``rate``: where ``rate_free`` is given, the cells outside it
are fixed at their start (MANAGE fixes every rate but those of the goods it does
not produce, whose rate rows are the government's). A subclass adds a charge per
unit bought through ``charge`` (MANAGE's emission tax, ``$ hasEmiT``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LEVEL_FLOOR, LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.core.variables import Variable


class AgentPrices(LevelBlock):
    """``agent_price(good, agent) = (1 + rate(good, agent))·price(good)``."""

    name: str = Field(default="AgentPrices")
    good_set: str
    agent_set: str
    agent_price: str  # declared
    rate: str  # declared
    price: str  # read
    cells: str  # 0/1 parameter over (good, agent): the rows
    rate_free: str | None = None  # 0/1 over (good, agent): the free rate cells
    row: str | None = None  # the family; default e_<agent_price>
    lower: float = LEVEL_FLOOR

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [self.good_set, self.agent_set]
        self.uses = [self.price]

    def charge(self, m: Any, good: str, agent: str) -> Any:
        """A charge per unit bought, added to the price: none here."""
        return 0

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        goods = set_manager.get(self.good_set).elements
        agents = set_manager.get(self.agent_set).elements
        shape = (len(goods), len(agents))
        cells = self.value(self.cells)
        if cells.shape != shape:
            raise ValueError(
                f"AgentPrices {self.name}: {self.cells} is {cells.shape}, "
                f"the sets give {shape}"
            )
        rows = {(goods[i], agents[j]) for i, j in zip(*np.nonzero(cells), strict=True)}
        dom = (self.good_set, self.agent_set)

        self.var(variables, self.agent_price, dom, shape, lower=self.lower)
        if self.rate_free is not None and self.rate not in self.start:
            raise ValueError(
                f"AgentPrices {self.name}: rate_free is given but {self.rate} "
                "is not in start; the fixed cells need their level"
            )
        start = np.broadcast_to(
            np.asarray(self.start.get(self.rate, 0.0), dtype=float), shape
        ).copy()
        lower: float | np.ndarray = -np.inf
        upper: float | np.ndarray = np.inf
        if self.rate_free is not None:
            free = self.value(self.rate_free) != 0
            lower = np.where(free, -np.inf, start)
            upper = np.where(free, np.inf, start)
        variables[self.rate] = Variable(
            name=self.rate, value=start, domains=dom, domain="Reals",
            lower=lower, upper=upper,
        )  # fmt: skip

        def agent_price(m: Any, idx: tuple[str, ...]) -> Any:
            g, a = idx
            if (g, a) not in rows:
                return None
            rhs = (1 + getattr(m, self.rate)[g, a]) * getattr(m, self.price)[g]
            return getattr(m, self.agent_price)[g, a] == rhs + self.charge(m, g, a)

        return [eq(self.row or f"e_{self.agent_price}", dom, agent_price)]
