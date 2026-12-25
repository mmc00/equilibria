"""The scaling of the model PATH solves: tiny levels stay visible to its tolerance."""

from __future__ import annotations

import pytest

from equilibria.solver.path_capi import _model_scaling


def test_ordinary_factors_come_from_the_largest_entry() -> None:
    # Jacobian [[200, 0], [1, 0.01]]: rows by 1/max, columns by max (y = col * x)
    scale_r, scale_c = _model_scaling(
        ["a", "b"], [55.0, 1.0], [200.0, 1.0, 0.01], [0, 1, 1], [0, 0, 1]
    )
    assert scale_r == pytest.approx([1.0 / 200.0, 1.0])
    assert scale_c == pytest.approx([200.0, 0.01])


def test_an_error_in_a_tiny_variable_is_not_a_tiny_residual() -> None:
    """z == 1e-10 * p and share * z == z / 2: 20 % off in z is 0.2, not 2e-11."""
    z = 1e-10
    # columns: z, p, share. row 0: z - 1e-10*p; row 1: share*z - z/2 at share=0.5;
    # row 2: p + share - 1.5
    scale_r, scale_c = _model_scaling(
        ["zcons[CHE,Services]", "pa", "xcshr"],
        [z, 1.0, 0.5],
        [1.0, -z, 0.0, z, 1.0, 1.0],
        [0, 0, 1, 1, 2, 2],
        [0, 1, 0, 2, 1, 2],
    )
    assert scale_c[0] == pytest.approx(1.0 / z)
    assert scale_r[0] * (1.2 * z - z) == pytest.approx(0.2)
    assert scale_r[1] * (0.6 * z - 0.5 * z) == pytest.approx(0.1)


def test_factors_of_ordinary_rows_and_columns_are_capped() -> None:
    scale_r, scale_c = _model_scaling(
        ["a", "b"], [1.0, 1.0], [2.0, 0.0], [0, 1], [0, 1]
    )
    assert scale_r[1] == 1e6
    assert scale_c[1] == 1e-6


@pytest.mark.integration
@pytest.mark.needs_path
def test_subpar_near_zero_does_not_give_a_false_optimum() -> None:
    """The 20x41 has SUBPAR = 1e-6 in half the goods of Switzerland. A smaller SUBPAR
    must barely move the solution; before, PATH said "optimal" with 881 cells wrong,
    ``xda`` by 10 %."""
    from equilibria.gtap import (
        GTAP,
        ClosureConfig,
        Exercise,
        gtap_static,
        load,
        shock,
    )
    from equilibria.sources import dataset_dir

    levels = []
    for subpar in (1e-4, 1e-8):
        params = load(dataset_dir("gtap7_3x3"))
        region = next(iter(params.sets.r))
        for good in list(params.sets.i)[::2]:
            params.elasticities.subpar[(region, good)] = subpar
        closure = ClosureConfig.gtap_default(unit_sigma="gempack")
        tariffs = {(i, d): 10.0 for i in params.sets.i for d in params.sets.r}
        exercise = Exercise(
            GTAP(params, closure, residual_region="ROW"),
            gtap_static("gtap", solve_check=True),
            shock=shock({"tm": tariffs}, params, closure),
        )
        codes = exercise.run()
        assert codes["shock"]["code"] == "optimal"
        assert exercise.model is not None
        levels.append(dict(exercise.model.values("xda", "shock")))
    far = {
        k: (a, levels[1][k])
        for k, a in levels[0].items()
        if abs(a - levels[1][k]) > 1e-3 * max(abs(a), 1e-6)
    }
    assert not far
