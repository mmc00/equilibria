"""SIMPLE against every recorded GEMSIM run of ``horridge_simple_d100``, cell by cell, at the
maintainer's tolerance (design Task 10)."""

from __future__ import annotations

import pytest
from tests.templates.horridge_simple._parity import assert_parity

from equilibria.templates.horridge_simple.cmf import experiments

DATASET = "horridge_simple_d100"


@pytest.mark.parametrize("experiment", experiments(DATASET))
def test_matches_gemsim(experiment: str) -> None:
    assert_parity(DATASET, experiment)
