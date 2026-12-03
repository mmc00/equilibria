"""GTAP 6.2 against every recorded GEMSIM run, cell by cell, at the
maintainer's tolerance (design, Decision 3; ``parity.TOL_POINTS``,
``parity.TOL_VALUES``): every percent and Divisia cell within 1e-4 points of
sl4dump.har and every updated.har value within 1e-5 relative, the shock walked
in K = 2 and K = 4 steps and combined by Richardson (the default; a single
K = 4 pass leaves the Divisia reports 6.7e-3 points off on 10x7 tariff).

Two exceptions, each proven and documented next to its number in
``parity.py``, both in gtap6_20x41 only:

1. ``qxw(MeatProd,CHN)`` and ``vxwfob(MeatProd,CHN)`` in the tariff runs
   (``parity.CELL_EXCEPTIONS``): GEMSIM's own Gragg 2-4-6 accuracy; the
   tariff_unemp cells are held at 1e-4 to GEMSIM's 20-40-60 rerun (0.006072
   and 0.000972), the tariff_std cells to 3.0e-3 against the recorded run.
2. VIWS, every cell, against GEMSIM's updated VXWD + sum_m VTWR: basedata.har
   breaks that identity (61 cells by more than 1e-5 on 20x41, counted by
   ``parity.value_identity_cells``, one more just under it), and our model
   enforces it (``test_gtap6_data.test_20x41_viws_identity``
   pins the data imbalance).

(change) and (linear,change) variables are compared but not judged: the
maintainer has not set their bound. gtap6_20x41 needs about 9 GB and 14
minutes per run: ``slow``, local only, one run at a time.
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
    "gtap6_20x41": (728483, 13385),
}
# VIWS cells compared against the updated identity (Exception 2)
IDENTITY_CELLS = {"gtap6_3x3": 0, "gtap6_10x7": 0, "gtap6_20x41": 61}

CASES = [
    pytest.param(ds, run, marks=[pytest.mark.slow] if ds == "gtap6_20x41" else [])
    for ds in COUNTS
    for run in experiments(ds)
]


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
