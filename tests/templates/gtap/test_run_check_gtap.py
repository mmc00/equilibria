"""GTAP's check of the solved point, on both backends and with no solver (MAR-371).

A stand-in solver says "optimal" and leaves the point it is told to.
"""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.sources import dataset_dir


def _run(backend: str, spoil: Any = None) -> Any:
    if backend == "family":
        pytest.importorskip("jax")
    from equilibria.gtap import GTAP, ClosureConfig, Exercise, gtap_static, load, shock

    p = load(str(dataset_dir("gtap7_3x3")))
    closure = ClosureConfig.gtap_default()

    def solver(model: Any) -> str:
        if spoil is not None and model.staged.period == "shock":
            spoil(model)
        return "optimal"

    ex = Exercise(
        GTAP(p, closure, residual_region=list(p.sets.r)[-1], backend=backend),
        gtap_static("gtap", solve_check=True, solver=solver),
        shock=shock(
            {"tm": {(i, r): 10.0 for i in p.sets.i for r in p.sets.r}}, p, closure
        ),
    )
    ex.run()
    return ex


def _income_leak(model: Any) -> None:
    """The residual region's saving is 0.01 off and ``walras`` itself still says 0, as
    in altertax, where the solve fixes ``walras`` and drops its row."""
    key = (model.residual_region,)
    model.set_value("rsav", key, "shock", model.value("rsav", key, "shock") + 0.01)
    model.set_value("walras", (), "shock", 0.0)


def _walras_off(model: Any) -> None:
    model.set_value("walras", (), "shock", 0.01)


@pytest.mark.parametrize("backend", ["pyomo", "family"])
def test_a_balanced_point_stays_optimal(backend: str) -> None:
    ex = _run(backend)
    assert ex.codes["check"]["code"] == "optimal"
    assert ex.codes["shock"]["code"] == "optimal"


@pytest.mark.parametrize(
    ("backend", "spoil"), [("pyomo", _income_leak), ("family", _walras_off)]
)
def test_a_point_off_walras_is_not_optimal(backend: str, spoil: Any) -> None:
    ex = _run(backend, spoil)
    assert ex.codes["check"]["code"] == "optimal"
    assert ex.codes["shock"]["code"].startswith("walras")
    with pytest.raises(RuntimeError, match="walras"):
        ex.require_solved()
    # the levels stay, to be looked at
    assert ex.model.value("yi", (ex.model.residual_region,), "shock") > 0


def test_the_message_names_the_worst_row() -> None:
    ex = _run("pyomo", _income_leak)
    found = ex.model.run_checks["shock"]
    assert found.worst_residual > 1e-3
    assert found.worst_row in ex.codes["shock"]["code"]


def test_a_price_on_its_floor_is_listed() -> None:
    def floor(model: Any) -> None:
        region = model.residual_region
        lo, _ = model.bounds("pi", "shock")[(region,)]
        assert lo > 0
        model.set_value("pi", (region,), "shock", lo)

    found = _run("pyomo", floor).model.run_checks["shock"]
    assert [n.split("[")[0] for n in found.on_floor] == ["pi"]
