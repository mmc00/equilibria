"""xgdp: E_xgdp's Divisia index as a Tornqvist chain over levels solves along
the shock (design Decision 1, Task 9)."""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.core.exercise import Exercise
from equilibria.templates.horridge_simple.recipe import simple_static
from equilibria.templates.horridge_simple.template import (
    HorridgeSimple,
    run_exercise,
)

# xgdp of the linearised TABLO solved exactly (scripts/horridge_simple/
# tablo_emulator.py, Gragg 4-6-8 extrapolated; 8-12-16 agrees to 3e-13).
# GEMSIM's sl4dump.har gives 1.629718 and 1.635857 (float32).
EXACT = {"prod_fixcap": 1.6297179669035358, "prod_mobcap": 1.6358575881187658}


def xgdp(ex: Any) -> float:
    m = ex.model
    return 100.0 * (m.value("XGDP", (), "shock") / m.value("XGDP", (), "check") - 1)


def _run(experiment: str, points: int) -> Any:
    from equilibria.templates.horridge_simple.cmf import read_cmf, run_cmf
    from equilibria.templates.horridge_simple.data import load_simple
    from equilibria.templates.horridge_simple.template import levels_shock

    run = read_cmf(
        run_cmf("horridge_simple", experiment), load_simple("horridge_simple")
    )
    ex = Exercise(
        HorridgeSimple(closure=run.closure),
        simple_static(xgdp_points=points),
        shock=levels_shock(run.shocks),
    )
    ex.run()
    return ex


@pytest.mark.parametrize("experiment", sorted(EXACT))
def test_xgdp_converges_to_the_tablo_in_1_over_k_squared(experiment: str) -> None:
    e16 = xgdp(_run(experiment, 16)) - EXACT[experiment]
    e32 = xgdp(_run(experiment, 32)) - EXACT[experiment]
    assert abs(e32) < 1e-6
    assert 3.5 < e16 / e32 < 4.5  # second order: halving the step quarters it


def test_the_path_leaves_the_shock_solution_as_it_was() -> None:
    """The path's solves are put back: every cell but XGDP is the same with
    1 point (no path) and with 32."""
    one, many = _run("prod_fixcap", 1).model, _run("prod_fixcap", 32).model
    for name, key in one.cells("shock"):
        if name != "XGDP":
            assert one.value(name, key, "shock") == many.value(name, key, "shock")


def test_no_factor_change_no_xgdp() -> None:
    """pfimp moves no factor total (xfac_i fixed, one price per factor): the
    Divisia index is 0 (GEMSIM: 0); the chain leaves its O(1/K^2) error, 3e-8."""
    assert abs(xgdp(run_exercise("horridge_simple", "pfimp_mobcap"))) < 1e-7


def test_xgdp_cannot_be_shocked() -> None:
    ex = Exercise(HorridgeSimple(), simple_static(), shock={"XGDP": 1.0})
    with pytest.raises(ValueError, match="after the solve"):
        ex.run()
