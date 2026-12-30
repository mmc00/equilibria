"""replicate() of the manage door: a recorded GAMS run through the door, every
cell of both years against GAMS at the map's tolerance."""

from __future__ import annotations

import pytest

from equilibria.manage._replicate import MANAGEReplication, experiments, replicate
from equilibria.sources import SourceError
from equilibria.templates.manage.shocks import SHOCKS


def test_experiments_are_the_baseline_and_the_shocks() -> None:
    assert experiments() == ("baseline", *SHOCKS)


@pytest.mark.needs_ipopt
def test_replicates_gams_vat_up() -> None:
    r = replicate("vat_up")
    assert isinstance(r, MANAGEReplication)
    assert sorted(r.reports) == ["2014", "2015"]
    assert r.over_tolerance() == []


def test_replicates_gams_vat_up_on_jax() -> None:
    pytest.importorskip("jax")
    r = replicate("vat_up", backend="family")
    assert sorted(r.reports) == ["2014", "2015"]
    assert r.over_tolerance() == [] and r.flips == 0


def test_unknown_experiment_lists_the_recorded_ones() -> None:
    with pytest.raises(ValueError, match="tariff_half"):
        replicate("tariff_quarter")


def test_missing_reference_says_where(monkeypatch) -> None:  # noqa: ANN001
    def gone(*a, **k):  # noqa: ANN002, ANN003, ANN202
        raise SourceError("no result for that dataset and tool")

    monkeypatch.setattr("equilibria.manage._replicate.reference", gone)
    with pytest.raises(FileNotFoundError, match=r"data/manage/gha_gtap9_shocks"):
        replicate("vat_up")
