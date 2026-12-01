"""SIMPLE closures: test that fixed cells match cmf exogenous after swaps."""

from __future__ import annotations

import pyomo.environ as pyo
import pytest

from equilibria.templates.horridge_simple.cmf import experiments, read_cmf, run_cmf
from equilibria.templates.horridge_simple.data import load_simple
from equilibria.templates.horridge_simple.template import HorridgeSimple


@pytest.mark.parametrize(
    "closure,dataset", [("fixcap", "horridge_simple"), ("mobcap", "horridge_simple")]
)
def test_period_model_fixes_cmf_exogenous_cells(closure: str, dataset: str) -> None:
    """period_model fixes exactly the cells the cmf specifies as exogenous.

    Uses the cmf as the source of truth for which cells are exogenous,
    accounting for swaps (fixcap vs mobcap).
    """
    template = HorridgeSimple(dataset=dataset)

    # Read a cmf for this closure
    exps = experiments(dataset)
    experiment = next(e for e in exps if closure in e.lower() or e == closure)

    # Get the exogenous cells from the cmf
    cmf_run = read_cmf(run_cmf(dataset, experiment), load_simple(dataset))
    cmf_exogenous_cells = cmf_run.exogenous_cells

    # Build period model with the cmf's exogenous cells
    pm = template.period_model(exogenous_cells=cmf_exogenous_cells)

    # Check that exactly these cells are fixed
    fixed_cells = set()
    for var in pm.component_objects(pyo.Var):
        if var.is_indexed():
            for idx in var:
                if var[idx].is_fixed():
                    fixed_cells.add(
                        (var.name, *idx) if isinstance(idx, tuple) else (var.name, idx)
                    )
        else:
            if var.is_fixed():
                fixed_cells.add((var.name,))

    assert fixed_cells == cmf_exogenous_cells, (
        f"Fixed cells {fixed_cells} != cmf exogenous {cmf_exogenous_cells}"
    )
