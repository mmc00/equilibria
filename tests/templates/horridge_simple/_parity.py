"""One recorded GEMSIM run against the template, at the maintainer's tolerance."""

from __future__ import annotations

from equilibria.templates.horridge_simple.parity import (
    TOL_POINTS,
    TOL_REL,
    TOL_VALUES,
    compare_run,
)
from equilibria.templates.horridge_simple.template import run_exercise


def assert_parity(dataset: str, experiment: str) -> None:
    """Every cell of the 25 mapped TABLO variables within 1e-4 percentage
    points and 1e-6 relative of sl4dump.har, and updated.har's values within
    2e-6 relative (GEMSIM's own updated values are up to 1.14e-6 off the exact
    TABLO solution, ours within 6.8e-8: see ``parity.TOL_VALUES``); the worst
    cell is named on failure."""
    ex = run_exercise(dataset, experiment)
    assert ex.codes is not None
    assert {p: c["code"] for p, c in ex.codes.items()} == {
        "base": "not solved", "check": "optimal", "shock": "optimal",
    }  # fmt: skip
    gaps = compare_run(ex.model, dataset, experiment)
    assert not gaps.pending
    assert gaps.compared > 0
    assert abs(gaps.points.value) <= TOL_POINTS, gaps.points
    assert abs(gaps.rel.value) <= TOL_REL, gaps.rel
    assert abs(gaps.values.value) <= TOL_VALUES, gaps.values
