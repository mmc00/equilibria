"""GTAP 6.2 against every recorded GEMSIM run, cell by cell, at the
maintainer's tolerance (design, Decision 3; ``parity.TOL_POINTS``,
``parity.TOL_VALUES``): every percent and Divisia cell within 1e-4 points of
sl4dump.har and every updated.har value within 1e-5 relative, the shock walked
in K = 2 and K = 4 steps and combined by Richardson (the default; a single
K = 4 pass leaves the Divisia reports 6.7e-3 points off on 10x7 tariff).

VIWS is compared, every cell, against GEMSIM's updated VXWD + sum_m VTWR:
the data break that identity on gtap6_20x41 and our model enforces it
(``parity.value_identity_cells``, with the evidence). The gtap6_20x41 tariff
runs compare against GEMSIM's Gragg 20-40-60 runs (``cmf.REFERENCE_STEPS``).

gtap6_20x41 is not run here: it takes about 14 minutes per run on Pyomo, past
the 3-minute Pyomo cap (ADR-0014). It was measured once on Pyomo (all 30 runs,
measurement.md) and is to be tested on JAX, the family backend (MAR-274, the
next stage). ``test_gtap6_cmf`` pins which GEMSIM run each 20x41 tariff run
compares against.

(change) and (linear,change) variables are compared but not judged: the
maintainer has not set their bound.
"""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.templates.gtap6.cmf import experiments
from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.parity import (
    CELL_EXCEPTIONS,
    compare_run,
    richardson_run,
)
from equilibria.templates.gtap6.recipe import newton_relative

# Cells compared and cells excluded (zero base data) per run, from the
# measurement at 11388ce2 (every one of the 234 sl4dump.har variables).
COUNTS = {
    "gtap6_3x3": (2176, 95),
    "gtap6_10x7": (22536, 676),
}
# VIWS cells compared against the updated identity (Exception 2)
IDENTITY_CELLS = {"gtap6_3x3": 0, "gtap6_10x7": 0}

CASES = [(ds, run) for ds in COUNTS for run in experiments(ds)]


@pytest.mark.needs_asl
@pytest.mark.needs_mumps
@pytest.mark.parametrize(("dataset", "experiment"), CASES)
def test_gtap6_matches_gemsim(dataset: str, experiment: str) -> None:
    status: list[str] = []

    def solver() -> Any:
        inner = newton_relative()

        def solve(pm: Any) -> str:
            code = inner(pm)
            status.append(code)
            return code

        return solve

    ours, values = richardson_run(dataset, experiment, steps=(2, 4), solver=solver)
    assert status and set(status) == {"optimal"}, status
    gaps = compare_run(ours, load_gtap6(dataset), dataset, experiment, values=values)
    assert gaps.pending == []
    compared = sum(v.compared for v in gaps.by_var.values())
    assert (compared, sum(gaps.excluded.values())) == COUNTS[dataset]
    assert gaps.identity_cells == {"VIWS": IDENTITY_CELLS[dataset]}
    expected = {
        f"{var}{cell}"
        for (ds, run, var, cell) in CELL_EXCEPTIONS
        if (ds, run) == (dataset, experiment)
    }
    assert set(gaps.exceptions) == expected
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)
