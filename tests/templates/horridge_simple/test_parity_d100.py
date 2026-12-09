"""SIMPLE against every recorded GEMSIM run of ``horridge_simple_d100``, cell by cell, at the
maintainer's tolerance (design Task 10)."""

from __future__ import annotations

import pytest
from tests.templates.horridge_simple._parity import assert_parity

from equilibria.core import time_cap
from equilibria.templates.horridge_simple.cmf import experiments

DATASET = "horridge_simple_d100"

# ADR-0014 exception approved by the maintainer on 2026-12-09 (MAR-298): one case
# takes ~75 s on a Mac and ~3 min on a CI runner, against the 3-minute Pyomo cap
# (build 42 s, 33 IPOPT solves of the XGDP Divisia path; measured with cProfile).
# The cap is raised to 6 minutes, not lifted, so a hang still stops. MAR-328 ports
# horridge_simple to JAX and removes this.
EXCEPTION_MINUTES = "6"


@pytest.fixture(autouse=True)
def _approved_pyomo_exception(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(time_cap.ALLOW_ENV, "1")
    monkeypatch.setenv(time_cap.MAX_ENV, EXCEPTION_MINUTES)


# One xdist worker for the whole file (CI runs ``--dist loadgroup``): a d100 run
# is about 1 min alone, but four of them side by side on a 4-core runner pass the
# 3-minute Pyomo cap (ADR-0014).
@pytest.mark.xdist_group("horridge_simple_d100")
@pytest.mark.parametrize("experiment", experiments(DATASET))
def test_matches_gemsim(experiment: str) -> None:
    assert time_cap.cap_minutes() == float(EXCEPTION_MINUTES)
    assert_parity(DATASET, experiment)
