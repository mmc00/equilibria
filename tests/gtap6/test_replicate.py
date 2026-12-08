"""replicate() of the gtap6 door: a recorded GEMSIM run, cell by cell."""

from __future__ import annotations

import pytest

from equilibria.gtap6 import _replicate
from equilibria.gtap6._replicate import replicate

# every test solves the model: Newton with MUMPS on the ASL evaluator
pytestmark = [pytest.mark.needs_asl, pytest.mark.needs_mumps]


def test_replicates_gemsim_tariff_std() -> None:
    gaps = replicate("gtap6_3x3", "tariff_std")
    assert gaps.over_tolerance() == []
    assert gaps.by_var  # every mapped variable was compared


def test_no_recorded_runs_says_where_they_live(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pip install has no data/: the error says the runs live in the repository."""
    monkeypatch.setattr(_replicate, "experiments", lambda dataset: [])
    with pytest.raises(FileNotFoundError, match=r"data/gtap6/gtap6_3x3"):
        replicate("gtap6_3x3", "tariff_std")


def test_unknown_run_lists_the_recorded_ones() -> None:
    with pytest.raises(FileNotFoundError, match="tariff_std"):
        replicate("gtap6_3x3", "no_such_run")
