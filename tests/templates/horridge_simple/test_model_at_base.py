"""SIMPLE's Pyomo period model: square in both closures on all 3 datasets."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
import pyomo.environ as pyo
import pytest
from pyomo.core.expr.visitor import identify_variables
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from equilibria.templates.horridge_simple.data import DATASETS
from equilibria.templates.horridge_simple.template import HorridgeSimple


def structure(pm: Any) -> tuple[int, int, int]:
    """(free cells, rows, structural rank: a maximum matching of rows to the
    free cells they read)."""
    col: dict[int, int] = {}
    for v in pm.component_data_objects(pyo.Var):
        if not v.fixed:
            col[id(v)] = len(col)
    r, c = [], []
    rows = list(pm.component_data_objects(pyo.Constraint, active=True))
    for k, con in enumerate(rows):
        for v in identify_variables(con.body, include_fixed=False):
            r.append(k)
            c.append(col[id(v)])
    a = coo_matrix((np.ones(len(r)), (r, c)), shape=(len(rows), len(col))).tocsr()
    match = maximum_bipartite_matching(a, perm_type="column")
    return len(col), len(rows), int((match >= 0).sum())


@pytest.mark.parametrize("closure", ["fixcap", "mobcap"])
@pytest.mark.parametrize("dataset", DATASETS)
def test_square_and_structurally_nonsingular(
    dataset: str, closure: Literal["fixcap", "mobcap"]
) -> None:
    pm = HorridgeSimple(dataset=dataset, closure=closure).period_model()
    free, rows, rank = structure(pm)
    assert free == rows == rank
