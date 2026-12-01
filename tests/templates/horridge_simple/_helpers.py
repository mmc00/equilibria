"""Build SIMPLE blocks alone at the calibrated base, and measure residuals."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import numpy as np
import pyomo.environ as pyo

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.core.sets import Set as ESet
from equilibria.core.variables import Variable
from equilibria.model import Model

DOMAINS: dict[str, tuple[str, ...]] = {
    "XT": ("NODE", "LOCUSR"), "PT": ("NODE", "LOCUSR"), "LAM": ("NODE", "LOCUSR"),
    "X": ("CS", "LOCUSR"), "PA": ("CS", "LOCUSR"), "RATE": ("CS", "LOCUSR"),
    "P": ("CS",), "XDEM": ("CS",), "XEXP": ("COM",), "FQEXP": ("COM",),
    "PHI": (), "PFIMP": ("COM",), "WTOT": ("LOCFIN",), "FTOT": ("LOCFIN",),
    "GDPINC": (), "GDPEXP": (), "BTOGDP": (), "XGDP": (), "XFAC_I": ("FAC",),
    "FFAC_I": ("FAC",), "FFAC": ("FAC", "IND"), "AFAC": ("FAC", "IND"),
}  # fmt: skip


class Given(Block):
    """Test-only block: declares variables fixed at given values."""

    name: str = "Given"
    given: dict[str, Any] = {}

    def setup(self, set_manager, parameters, variables):  # noqa: ANN001, ANN201
        for var, value in self.given.items():
            arr = np.atleast_1d(np.asarray(value, dtype=float))
            variables[var] = Variable(
                name=var, value=arr, domains=DOMAINS[var], domain="Reals",
                lower=float("-inf"), upper=float("inf"),
            )  # fmt: skip
        return []


def block_at_base(block: Block, cal: Any) -> Any:
    """Pyomo model of ``block`` alone, every other variable at its base."""
    model = Model(name=f"{block.name}_at_base")
    model.add_sets([ESet(name=k, elements=tuple(v)) for k, v in cal.sets.items()])
    model.add_block(block)
    others = {k: v for k, v in cal.base.items() if k not in model.variable_manager}
    model.add_block(Given(given=others))
    backend = PyomoBackend()
    backend.build(model)
    return backend.pyomo_model


def max_residual(pm: Any, names: Iterable[str]) -> float:
    worst = 0.0
    for name in names:
        con = pm.find_component(f"{name}_con")
        assert con is not None, f"no equation {name}"
        for c in con.values():
            worst = max(worst, abs(pyo.value(c.body) - pyo.value(c.upper)))
    return worst


def row_count(pm: Any, name: str) -> int:
    return len(pm.find_component(f"{name}_con"))
