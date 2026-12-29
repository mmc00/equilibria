"""An equation over a set used twice, ``("s", "s")``, keeps every one of its rows.

The backend named the index of each dimension after its set, so the second dimension
reused the values of the first and the rows outside them were lost with no error
(MAR-265).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from equilibria import Model
from equilibria.backends import PyomoBackend
from equilibria.core import Set, Variable
from equilibria.core.symbolic_equations import SymbolicEquation

ROWS = {("a", "b"), ("a", "c"), ("b", "c")}


class _Pairs(SymbolicEquation):
    """``x[i, j] == 1`` for the pairs in ``ROWS``: "c" is never the first index."""

    name: str = "pairs"
    domains: tuple = ("s", "s")
    description: str = "A row by ordered pair of the same set."

    def build_expression(self, pyomo_model: Any, indices: tuple[str, ...]) -> Any:
        return pyomo_model.x[indices] == 1.0 if indices in ROWS else None


def test_an_equation_over_a_repeated_set_keeps_every_row() -> None:
    model = Model(name="RepeatedDomain")
    model.add_set(Set(name="s", elements=("a", "b", "c")))
    model.add_variable(Variable(name="x", value=np.ones((3, 3)), domains=("s", "s")))
    model.add_equation(_Pairs())  # ty: ignore[invalid-argument-type]
    backend = PyomoBackend()
    backend.build(model)
    assert backend.pyomo_model is not None
    rows = backend.pyomo_model.component("pairs_con")
    assert rows is not None
    assert set(rows.keys()) == ROWS
