"""The Hermite path on solved GTAPCOUR states (change gtapcour-hermite-path):
the filled path passes through its nodes, a step starts from the polynomial
through the steps before it, and a path too short to differentiate raises."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

pytest.importorskip("jax")

from equilibria.core.recipe import StepContext  # noqa: E402
from equilibria.templates.gtap6.blocks import CARRY  # noqa: E402
from equilibria.templates.gtap6.hermite import (  # noqa: E402
    node_derivatives,
    path_state,
)
from equilibria.templates.gtap6.recipe import newton_family_relative  # noqa: E402
from equilibria.templates.gtap6.steps import extrapolate_from_priors  # noqa: E402
from equilibria.templates.gtapcour.cmf import load_run  # noqa: E402
from equilibria.templates.gtapcour.parity import hermite_run  # noqa: E402
from equilibria.templates.gtapcour.reports import path_states  # noqa: E402
from equilibria.templates.gtapcour.template import (  # noqa: E402
    gtapcour_path,
    levels_shock,
    run_exercise,
)

DS, EXP, NODES = "gtapcour_28x3", "endow_enfenr", 5


@pytest.fixture(scope="module")
def path() -> Any:
    return run_exercise(DS, EXP, steps=NODES, backend="family", extrapolate=True,
                        solver=newton_family_relative(sizes="first"))  # fmt: skip


@pytest.mark.needs_mumps
def test_filled_path_passes_through_the_nodes(path: Any) -> None:
    cal = path.template.calibration()
    states = path_states(path.model, cal)
    derivs = node_derivatives(states)
    for k, node in enumerate(states):
        s = path_state(states, derivs, k / NODES, cal)
        for key in derivs[k]:
            np.testing.assert_allclose(s.a[key], node.a[key], rtol=1e-12, atol=1e-14,
                                       err_msg=f"node {k} {key}")  # fmt: skip


@pytest.mark.needs_mumps
def test_step_starts_from_the_steps_before(path: Any) -> None:
    """step_4 restarted: every free cell at 3 x3 - 3 x2 + x1, the exogenous
    cells and the Divisia carry untouched."""
    m = path.model
    recipe = gtapcour_path(steps=NODES)
    period = next(p for p in recipe.periods if p.name == "step_4")
    before = {n: m.values(n, "step_4") for n in m.var_names()}
    ctx = StepContext(model=m, template=path.template, recipe=recipe, period=period,
                      prior=recipe.prior(period), shock=levels_shock(load_run(DS, EXP).shocks))  # fmt: skip
    extrapolate_from_priors(ctx)
    exo = m.exogenous()
    for name in m.var_names():
        x3, x2, x1 = (m.values(name, p) for p in ("step_3", "step_2", "step_1"))
        now = m.values(name, "step_4")
        for k, v in now.items():
            if name in CARRY or (name, k) in exo:
                assert v == before[name][k], (name, k)
            else:
                assert v == pytest.approx(3 * x3[k] - 3 * x2[k] + x1[k],
                                          rel=1e-12, abs=1e-14), (name, k)  # fmt: skip


def test_too_few_nodes_raise() -> None:
    with pytest.raises(ValueError, match="needs 5 nodes"):
        hermite_run(DS, EXP, nodes=4)


def test_unknown_sizes_raise() -> None:
    with pytest.raises(ValueError, match="sizes="):
        newton_family_relative(sizes="end")  # ty: ignore[invalid-argument-type]
