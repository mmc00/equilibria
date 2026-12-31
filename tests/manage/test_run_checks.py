"""What a MANAGE run measures in each year it solves (``equilibria.doctor.check_run``)."""

from __future__ import annotations

from typing import Any

import pytest

from equilibria.doctor import MISSING, OK, check_run
from equilibria.manage import MANAGE, Exercise, load, manage_one_year
from equilibria.templates.manage.run_checks import walras_gap


@pytest.mark.parametrize("backend", ["pyomo", "family"])
def test_a_solver_that_only_says_optimal_is_caught(backend: Any) -> None:
    pytest.importorskip("jax" if backend == "family" else "pyomo")
    ex = Exercise(
        MANAGE(dataset=load("gha_gtap9"), backend=backend),
        manage_one_year(solver=lambda _model: "optimal"),
    )
    ex.run()
    assert ex.codes is not None
    assert "is off by" in ex.codes["2015"]["code"]
    found = {c.name: c for c in check_run(ex)}
    assert found["2015: equations"].status == MISSING
    assert found["2015: signs"].status == OK

    # the gap is the row's, not the level of ``walras``, and measuring moves nothing
    model: Any = ex.model
    before = walras_gap(model, "2015")
    model.set_value("savf", (), "2015", model.value("savf", (), "2015") + 500.0)
    model.set_value("walras", (), "2015", 7.0)
    after = walras_gap(model, "2015")
    assert after - before == pytest.approx(500.0 * model.value("er", (), "2015"))
    assert model.value("walras", (), "2015") == 7.0
