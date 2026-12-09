"""SIMPLE against every recorded GEMSIM run of ``horridge_simple_d100``, cell by cell, at the
maintainer's tolerance (design Task 10)."""

from __future__ import annotations

import pytest
from tests.templates.horridge_simple._parity import assert_parity

from equilibria.templates.horridge_simple.cmf import experiments

DATASET = "horridge_simple_d100"


# One xdist worker for the whole file (CI runs ``--dist loadgroup``): a d100 run
# is about 1 min alone, but four of them side by side on a 4-core runner pass the
# 3-minute Pyomo cap (ADR-0014).
@pytest.mark.xdist_group("horridge_simple_d100")
@pytest.mark.parametrize("experiment", experiments(DATASET))
def test_matches_gemsim(experiment: str) -> None:
    assert_parity(DATASET, experiment)
