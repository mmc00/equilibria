"""GTAPCOUR against every recorded run, cell by cell, at the maintainer's
tolerance (measurement.md of the gtapcour-levels-template change;
``parity.TOL_REL``, ``parity.TOL_POINTS``, ``parity.TOL_VALUES``): every
percent and Divisia cell within 1e-5 of its level (or 1e-4 points below
-90 %), every updated.har value (with CVR and SCAL) within 1e-5 relative.
Each run is walked in K and 2K steps and combined by Richardson
(``parity.STEPS``: 4/8, 8/16 for the five FTA runs); the FTA runs compare
against RunGTAP's gtapcour.exe at 40-80-120 (``cmf.reference_run``).

Two runs go to PR CI, about 0.9 minutes each on the Mac: endow_enfenr and
mlnefetr, the ml run with the largest gap. The other 15 are ``slow`` (about
17 minutes, the FTA runs 1.9 each) and run locally (maintainer,
2026-12-05).

(change) and (linear,change) variables are compared but not judged, as gtap6.
"""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.templates.gtap6.recipe import newton_relative
from equilibria.templates.gtapcour.cmf import experiments
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.parity import (
    CELL_EXCEPTIONS,
    compare_run,
    richardson_run,
)

DS = "gtapcour_28x3"
# Cells compared and cells excluded (zero base data) per run, every one of the
# 252 sl4dump.har variables.
COUNTS = (39320, 693)
IN_CI = ("endow_enfenr", "mlnefetr")

CASES = [
    pytest.param(e, id=e, marks=() if e in IN_CI else pytest.mark.slow)
    for e in experiments(DS)
]


@pytest.mark.needs_asl
@pytest.mark.needs_mumps
@pytest.mark.parametrize("experiment", CASES)
def test_gtapcour_matches_gempack(experiment: str) -> None:
    status: list[str] = []

    def solver() -> Any:
        inner = newton_relative()

        def solve(pm: Any) -> str:
            code = inner(pm)
            status.append(code)
            return code

        return solve

    ours, values, ends = richardson_run(DS, experiment, solver=solver)
    assert status and set(status) == {"optimal"}, status
    gaps = compare_run(ours, load_gtapcour(DS), DS, experiment, values, ends)
    assert len(gaps.by_var) == 252
    compared = sum(v.compared for v in gaps.by_var.values())
    assert (compared, sum(gaps.excluded.values())) == COUNTS
    expected = {
        f"{v}{c}" for (ds, e, v, c) in CELL_EXCEPTIONS if (ds, e) == (DS, experiment)
    }
    assert set(gaps.exceptions) == expected
    over = gaps.over_tolerance()
    assert not over, "\n".join(over)
