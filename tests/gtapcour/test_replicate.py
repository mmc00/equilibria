"""replicate() of the gtapcour door: a recorded GEMPACK run, cell by cell."""

from __future__ import annotations

import pytest

from equilibria.gtapcour import _replicate
from equilibria.gtapcour._replicate import replicate


@pytest.mark.needs_asl
@pytest.mark.needs_mumps
def test_replicates_gempack_endow_enfenr() -> None:
    """On JAX, as the CI's own parity test of this run (Pyomo: the slow suite)."""
    pytest.importorskip("jax")
    gaps = replicate("gtapcour_28x3", "endow_enfenr", backend="family")
    assert gaps.over_tolerance() == []
    assert gaps.by_var


def test_no_recorded_runs_says_where_they_live(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_replicate, "experiments", lambda dataset: [])
    with pytest.raises(FileNotFoundError, match=r"data/gtapcour/gtapcour_28x3"):
        replicate("gtapcour_28x3", "endow_enfenr")


def test_unknown_run_lists_the_recorded_ones() -> None:
    with pytest.raises(FileNotFoundError, match="endow_enfenr"):
        replicate("gtapcour_28x3", "no_such_run")
