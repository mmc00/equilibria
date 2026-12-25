"""One parent for every balancing method, and one call for a SAM and a MIP."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from equilibria.babel.sam import SAM
from equilibria.sam_tools import (
    GRAS,
    IPFP,
    RAS,
    Balancer,
    CrossEntropy,
    MIPData,
    Sam,
    SignedRAS,
)
from equilibria.sam_tools.checks import unbalanced_accounts

NAMES = ["agr", "ind", "ser", "gov"]
ALL: list[Balancer] = [
    RAS(),
    GRAS(),
    SignedRAS(),
    CrossEntropy(),
    IPFP(np.ones((4, 4), dtype=bool)),
]


def matrix(negative: bool = False) -> np.ndarray:
    values = 100.0 * (1.0 + np.random.default_rng(0).random((4, 4)))
    if negative:
        values[1, 3] = -30.0
    return values


def sam(values: np.ndarray) -> Sam:
    keys = [("A", name) for name in NAMES]
    return Sam.from_matrix(values, keys, keys)


def mip(noise: float = 0.05, stocks: float = 0.0) -> MIPData:
    """Four industries whose production is not what they pay nor what is bought."""
    rng = np.random.default_rng(1)
    z_d = 100.0 * rng.random((4, 4))
    z_m = 10.0 * rng.random((4, 4))
    va = 50.0 + 100.0 * rng.random((2, 4))
    x = z_d.sum(axis=0) + z_m.sum(axis=0) + va.sum(axis=0)
    left = x - z_d.sum(axis=1)
    f_d = np.column_stack([left - stocks, np.full(4, stocks)])
    z_d = z_d * (1.0 + noise * rng.standard_normal((4, 4)))
    demand = ["household", "stocks"]
    return MIPData(
        Z_d=pd.DataFrame(z_d, NAMES, NAMES),
        Z_m=pd.DataFrame(z_m, NAMES, NAMES),
        F_d=pd.DataFrame(f_d, NAMES, demand),
        F_m=pd.DataFrame(np.ones((4, 2)), NAMES, demand),
        VA=pd.DataFrame(va, ["labour", "capital"], NAMES),
        X=pd.Series(x, NAMES),
    )


def by_name(methods: list[Balancer]) -> pytest.MarkDecorator:
    return pytest.mark.parametrize("method", methods, ids=lambda m: m.name)


@by_name(ALL)
def test_every_method_balances_a_sam(method: Balancer) -> None:
    table = sam(matrix())
    before = table.to_dataframe()
    result = method.balance(table)
    assert isinstance(method, Balancer)
    assert isinstance(result.table, Sam)
    assert result.method == method.name
    assert result.gap_after < 1e-8 < result.gap_before
    assert not unbalanced_accounts(result.table.to_dataframe())
    pd.testing.assert_frame_equal(table.to_dataframe(), before)  # a copy is balanced


@by_name(ALL)
def test_every_method_balances_a_mip(method: Balancer) -> None:
    table = mip()
    result = method.balance(table)
    assert isinstance(result.table, MIPData)
    assert result.gap_after < 1e-6 < result.gap_before
    for same in ("Z_m", "F_m", "VA"):
        pd.testing.assert_frame_equal(getattr(result.table, same), getattr(table, same))
    assert result.table.product_names == NAMES


def test_the_sam_of_babel_balances_too() -> None:
    table = SAM(data=pd.DataFrame(matrix(), NAMES, NAMES), name="mine")
    result = GRAS().balance(table)
    assert isinstance(result.table, SAM)
    assert result.table.name == "mine"
    assert result.gap_after < 1e-8


def test_gras_keeps_the_signs_of_a_sam_and_a_mip() -> None:
    values = matrix(negative=True)
    after = GRAS().balance(sam(values)).table.matrix
    np.testing.assert_array_equal(np.sign(after), np.sign(values))
    table = mip(stocks=-5.0)
    assert (GRAS().balance(table).table.F_d["stocks"] < 0).all()


def test_gras_divides_a_negative_cell_and_signed_ras_multiplies_it() -> None:
    row, totals = np.array([[100.0, -20.0]]), np.array([90.0])
    one = np.ones(1)
    for method, cells in ((GRAS(), [108.4, -18.4]), (SignedRAS(), [112.5, -22.5])):
        factor = method.factors(row, one, np.ones(2), totals)
        np.testing.assert_allclose(
            method.apply(row, factor, np.ones(2))[0], cells, atol=0.05
        )


def test_a_table_that_cannot_be_balanced_stops() -> None:
    values = matrix()
    values[:, 0] = 0.0  # agr receives and never pays
    with pytest.raises(ValueError, match="SAM does not balance after gras"):
        GRAS().balance(sam(values))
    table = mip()
    table.VA.iloc[0, 0] += 1e4  # agr pays more than it produces
    with pytest.raises(ValueError, match="MIP does not balance after ras") as error:
        RAS().balance(table)
    assert "industry agr" in str(error.value)


def test_signed_ras_does_not_overflow_when_it_does_not_converge() -> None:
    rng = np.random.default_rng(3)
    for _ in range(100):
        values = rng.random((4, 4))
        values[rng.random((4, 4)) < 0.12] *= -0.5
        target = (values.sum(axis=0) + values.sum(axis=1)) / 2
        with np.errstate(over="raise", invalid="raise"):
            result = SignedRAS().scale(values, target, target, max_iterations=300)
        assert np.isfinite(result.matrix).all()


def test_a_new_method_only_says_how_it_finds_a_factor() -> None:
    class Half(RAS):
        """Moves half of the way in each pass."""

        name = "half"

        def factors(self, seed, own, other, targets):  # noqa: ANN001, ANN202
            return np.sqrt(own * super().factors(seed, own, other, targets))

    assert Half().balance(sam(matrix())).gap_after < 1e-8
    assert Half().balance(mip()).gap_after < 1e-6
