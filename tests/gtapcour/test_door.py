"""The equilibria.gtapcour door end to end: a user's own shock with door imports only."""

from __future__ import annotations

import pytest

from equilibria.gtapcour import (
    ClosureConfig,
    Exercise,
    Gtapcour,
    experiments,
    gtapcour_path,
    load,
    results,
    shock,
)


@pytest.mark.needs_asl
@pytest.mark.needs_mumps
def test_a_users_shock_through_the_door() -> None:
    data, closure = load("gtapcour_28x3"), ClosureConfig.enfenr()
    ex = Exercise(
        Gtapcour(dataset=data, closure=closure),
        gtapcour_path(steps=2),
        shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, closure),
    )
    ex.run()
    r = results(ex, richardson=False)
    assert list(r.summary.index) == ["MOR", "EU", "ROW"]
    assert r.tables["qxs"].loc[("txt", "EU", "MOR"), "pct"] > 0  # cheaper EU textiles
    assert r.tables["firms"].loc[("txt", "MOR"), "pct"] < 0  # Moroccan firms exit


def test_recorded_runs_are_listed() -> None:
    assert "endow_enfenr" in experiments("gtapcour_28x3")
