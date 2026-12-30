"""replicate() of the manage door: a recorded GAMS run through the door, every
cell of both years against GAMS at the map's tolerance."""

from __future__ import annotations

import pytest

from equilibria.manage._replicate import (
    YEAR_RUNS,
    MANAGEReplication,
    experiments,
    replicate,
)
from equilibria.sources import SourceError
from equilibria.templates.manage.shocks import SHOCKS


def test_experiments_are_the_baseline_the_shocks_and_the_years() -> None:
    assert experiments() == ("baseline", *SHOCKS, *YEAR_RUNS)


@pytest.mark.parametrize("name", YEAR_RUNS)
def test_replicates_gams_year_by_year(name: str) -> None:
    """To 2016 here; scripts/manage/parity_matrix.py --years runs them to 2030."""
    pytest.importorskip("jax")
    r = replicate(name, backend="family", last=2016)
    assert list(r.reports) == ["2014", "2015", "2016"]
    assert r.over_tolerance() == [] and r.flips == 0


def test_last_is_for_the_runs_of_several_years() -> None:
    with pytest.raises(ValueError, match="run of 2015 only"):
        replicate("vat_up", last=2016)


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
    with pytest.raises(FileNotFoundError, match=r"data/manage/gha_gtap9_policy_years"):
        replicate("vat_up_2016")
