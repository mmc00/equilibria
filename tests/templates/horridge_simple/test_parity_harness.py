"""The comparison harness against GEMSIM's sl4dump.har, on prod_fixcap (small).

No tolerance here (design Task 8): these tests check the harness itself, with
a model whose shock period is GEMSIM's own result (every gap must be 0) and
the same model with one cell moved (that cell must be the worst)."""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.templates.horridge_simple.parity import (
    VARIABLES,
    compare_run,
    gemsim_accuracy,
    levels_index,
    reference_changes,
)
from equilibria.templates.horridge_simple.template import run_exercise

SMALL, EXP = "horridge_simple", "prod_fixcap"


class ShockIs:
    """A run's model with the shock period replaced by given levels."""

    def __init__(self, model: Any, shock: dict[tuple[str, tuple], float]) -> None:
        self.model, self.shock = model, shock

    def value(self, name: str, key: tuple, period: str) -> float:
        if period == "shock" and (name, key) in self.shock:
            return self.shock[(name, key)]
        return self.model.value(name, key, period)


@pytest.fixture(scope="module")
def run() -> Any:
    return run_exercise(SMALL, EXP)


@pytest.fixture(scope="module")
def gemsim_levels(run: Any) -> dict[tuple[str, tuple], float]:
    """GEMSIM's result as levels on our check period."""
    m, out = run.model, {}
    for name, cells in reference_changes(SMALL, EXP).items():
        if name not in VARIABLES:
            continue
        var, template, kind = VARIABLES[name]
        for index, x in cells.items():
            key = levels_index(template, index)
            check = m.value(var, key, "check")
            out[(var, key)] = check + x if kind == "change" else check * (1 + x / 100)
    return out


def test_every_cell_is_compared_or_excluded(run: Any) -> None:
    """266 cells in the 25 mapped variables; 42 have a zero base: 30 x and 9
    xcomp with USE = 0, xfac(Labor,rsd), xexp(rsd), xdem(rsd,imp)."""
    gaps = compare_run(run.model, SMALL, EXP)
    assert gaps.compared + gaps.excluded == 266
    assert gaps.excluded == 42
    assert {k: v[3] for k, v in gaps.by_var.items() if v[3]} == {
        "x": 30, "xcomp": 9, "xfac": 1, "xexp": 1, "xdem": 1,
    }  # fmt: skip
    assert not gaps.pending


def test_gemsim_against_itself_has_no_gap(run: Any, gemsim_levels: dict) -> None:
    gaps = compare_run(ShockIs(run.model, gemsim_levels), SMALL, EXP)
    assert abs(gaps.points.value) < 1e-9
    assert abs(gaps.rel.value) < 1e-12


def test_a_moved_cell_is_the_worst(run: Any, gemsim_levels: dict) -> None:
    moved = dict(gemsim_levels)
    moved[("X", ("mnf.dom", "Hou"))] *= 1.001
    gaps = compare_run(ShockIs(run.model, moved), SMALL, EXP)
    assert gaps.points.cell == "x(mnf,dom,Hou)"
    assert gaps.rel.value == pytest.approx(1e-3, rel=1e-9)


def test_the_run_is_measured(run: Any) -> None:
    """The real run: every metric is a number and names a cell (the values
    are the measurement, not checked against a tolerance here)."""
    gaps = compare_run(run.model, SMALL, EXP)
    for gap in (gaps.points, gaps.rel, gaps.values):
        assert gap.cell and gap.value == gap.value  # not NaN
    assert gemsim_accuracy(SMALL, EXP) == "1@5, 215@6"


def test_a_nan_gap_raises() -> None:
    from equilibria.templates.horridge_simple.parity import Gap

    with pytest.raises(ValueError, match="NaN"):
        Gap().offer(float("nan"), "x(a)", float("nan"), 1.0)


def test_a_nan_in_our_model_raises(run: Any, gemsim_levels: dict) -> None:
    broken = dict(gemsim_levels)
    broken[("XT", ("out", "srv"))] = float("nan")
    with pytest.raises(ValueError, match="NaN"):
        compare_run(ShockIs(run.model, broken), SMALL, EXP)
