"""The equilibria.gtap6 door end to end: a user's own shock with door imports only."""

from __future__ import annotations

import pytest

from equilibria.gtap6 import (
    ClosureConfig,
    Exercise,
    Gtap6,
    experiments,
    gtap6_path,
    load,
    results,
    shock,
)

# every test solves the model: Newton with MUMPS on the ASL evaluator
pytestmark = [pytest.mark.needs_asl, pytest.mark.needs_mumps]


def test_a_users_shock_through_the_door() -> None:
    data = load("gtap6_3x3")
    closure = ClosureConfig.std()
    ex = Exercise(
        Gtap6(dataset=data, closure=closure),
        gtap6_path(steps=2),
        shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, closure.closure),
    )
    ex.run()
    r = results(ex)
    assert list(r.summary.index) == ["USA", "EU_28", "ROW"]
    assert (
        r.tables["qxs"].loc[("Food", "EU_28", "ROW"), "pct"] > 0
    )  # ROW cuts its tariff on EU food


def test_recorded_runs_are_listed() -> None:
    assert "tariff_std" in experiments("gtap6_3x3")
