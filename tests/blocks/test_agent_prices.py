"""AgentPrices, ``paf = (1 + t)·pa``, on a toy of 2 goods x 2 agents.

The row is MANAGE-WB's ``e_paf`` (``data/manage/gams/inc/model.inc:2644-2649``),
written here by hand: ``paf(i,aa) = (1 + tPaf(i,aa))·pa(i)``. Cell (g2, a2) has no
SAM flow, so it has no row. The rate is free only where ``free`` is 1.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.trade import AgentPrices
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model
from equilibria.templates.manage.residuals import block_residuals

GOODS = ("g1", "g2")
AGENTS = ("a1", "a2")
PA = np.array([1.3, 0.7])
TAX = np.array([[0.10, 0.25], [0.05, 0.0]])
CELLS = np.array([[1.0, 1.0], [1.0, 0.0]])
FREE = np.array([[0.0, 1.0], [0.0, 0.0]])


class Given(Block):
    """``pa``, which the block reads and does not declare."""

    name: str = "Given"

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        variables["pa"] = Variable(
            name="pa", value=PA, domains=("G",), domain="Reals",
            lower=-float("inf"), upper=float("inf"),
        )  # fmt: skip
        return []


def _build(start: dict[str, Any] | None = None, rate_free: bool = True) -> Any:
    block = AgentPrices(
        values={"cells": CELLS, "free": FREE},
        start={"tPaf": TAX} if start is None else start,
        good_set="G",
        agent_set="A",
        agent_price="paf",
        rate="tPaf",
        price="pa",
        cells="cells",
        rate_free="free" if rate_free else None,
    )
    model = Model(name="toy_agent_prices")
    model.add_sets([ESet(name="G", elements=GOODS), ESet(name="A", elements=AGENTS)])
    model.add_block(block)
    model.add_block(Given())
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def _point(pm: Any) -> None:
    """paf at the formula's value, by hand."""
    for i, g in enumerate(GOODS):
        for j, a in enumerate(AGENTS):
            pm.paf[g, a].set_value((1 + TAX[i, j]) * PA[i], skip_validation=True)


def test_agent_prices_row_holds_at_the_formula() -> None:
    pm = _build()
    _point(pm)
    rows = block_residuals(pm, ("e_paf",))["e_paf"]
    assert set(rows) == {("g1", "a1"), ("g1", "a2"), ("g2", "a1")}
    assert max(abs(r) for r in rows.values()) < 1e-14


def test_agent_prices_row_moves_with_a_rate() -> None:
    pm = _build()
    _point(pm)
    pm.tPaf["g1", "a2"].set_value(0.4, skip_validation=True)
    rows = block_residuals(pm, ("e_paf",))["e_paf"]
    assert rows[("g1", "a2")] == pytest.approx(-0.15 * PA[0], rel=1e-12)
    assert abs(rows[("g1", "a1")]) < 1e-14


def test_agent_prices_fix_the_rates_outside_rate_free() -> None:
    pm = _build()
    for (g, a), v in pm.tPaf.items():
        free = FREE[GOODS.index(g), AGENTS.index(a)] != 0
        assert (v.lb is None) == free, (g, a)
        if not free:
            assert v.lb == v.ub == TAX[GOODS.index(g), AGENTS.index(a)]


def test_agent_prices_rate_free_needs_a_start() -> None:
    with pytest.raises(ValueError, match="tPaf"):
        _build(start={})
    _build(start={}, rate_free=False)  # no rate_free: nothing to fix
