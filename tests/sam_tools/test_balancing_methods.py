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
    FilledRAS,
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
    FilledRAS(),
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


def test_gras_gives_the_example_of_the_papers() -> None:
    """The example of Temurshoev, Miller and Bouwmeester (2013), with the results in the
    tests of zauster/riot on GitHub. Its last column has no positive cell."""
    first = np.array([[7, 3, 5, -3], [2, 9, 8, 0], [-2, 0, 2, 0]])
    rows, cols = np.array([15, 26, -1]), np.array([9, 16, 17, -2])
    expected = [
        [8.424340881, 3.375237362, 5.200422021, -2.0],
        [3.000997078, 12.624763744, 10.374239178, 0.0],
        [-2.425339135, 0.0, 1.425339135, 0.0],
    ]
    result = GRAS().scale(first, rows, cols)
    assert result.converged
    np.testing.assert_allclose(result.matrix, expected, atol=1e-5)


def test_gras_gives_the_published_migration_table() -> None:
    """Coleman (2016), "A SAS Macro for Implementing the Generalized RAS Algorithm", MPRA
    78182, tables 1 and 3: net migration in Japan, printed as whole numbers."""
    first = [
        [-561, -3715, 25566, -583, -11509],
        [-80810, -102454, -92620, -96156, -119310],
        [208016, 241799, 237025, 253926, 283776],
        [-57369, -56726, -72701, -56320, -33060],
        [77287, 125944, 90937, 100310, 136377],
        [-39182, -46038, -46995, -53327, -61643],
        [-35808, -53560, -46803, -45301, -60257],
        [-79313, -115441, -101406, -113161, -184552],
    ]
    rows = [-52976, -583301, 1218828, -251318, 551007, -329777, -296668, -788929]
    cols = [-104715, -91963, -97550, -105037, -133869]
    expected = [
        [-2264, -13999, 6714, -2257, -41170],
        [-102041, -120822, -110380, -116488, -133570],
        [194606, 242217, 234952, 247612, 299442],
        [-54966, -50759, -65741, -51770, -28083],
        [75124, 131081, 93656, 101630, 149517],
        [-55613, -61026, -62953, -72616, -77570],
        [-46821, -65405, -57758, -56829, -69854],
        [-112739, -153250, -136041, -154320, -232580],
    ]
    result = GRAS().scale(
        np.array(first), np.array(rows), np.array(cols), tolerance=1e-6
    )
    assert result.converged
    np.testing.assert_allclose(result.matrix, expected, atol=0.5)


def test_gras_leaves_alone_a_matrix_that_has_its_totals() -> None:
    """The first form of GRAS (2003) changes it; the one that is used now does not."""
    first = np.array([[7.0, 3, 5, -3], [2, 9, 8, 1], [-2, 0, 2, 1]])
    result = GRAS().scale(first, first.sum(axis=1), first.sum(axis=0))
    assert result.iterations == 1
    np.testing.assert_allclose(result.matrix, first, rtol=1e-12)


@by_name([RAS(), GRAS()])
def test_a_row_with_a_total_of_zero_is_emptied(method: Balancer) -> None:
    rows, cols = np.array([0.0, 50.0, 60.0, 70.0]), np.full(4, 45.0)
    result = method.scale(matrix(), rows, cols)
    assert result.converged
    assert (result.matrix[0] == 0.0).all()
    values = matrix(negative=True)
    assert GRAS().scale(values, rows, cols).converged


def test_ipfp_gives_the_example_of_ipfn() -> None:
    """The example in the code of Dirguis/ipfn, where rows and columns have odds ratios
    that do not change: that and the totals are the whole solution."""
    first = np.array([[8.0, 4, 6, 7], [3, 6, 5, 2], [9, 11, 3, 1]])
    rows, cols = np.array([20.0, 18, 22]), np.array([18.0, 16, 12, 14])
    after = IPFP(np.ones((3, 4), dtype=bool)).scale(first, rows, cols).matrix
    np.testing.assert_allclose(after.sum(axis=1), rows, atol=1e-7)
    np.testing.assert_allclose(after.sum(axis=0), cols, atol=1e-7)

    def odds(m: np.ndarray) -> np.ndarray:
        return m[1:, 1:] * m[0, 0] / (m[1:, :1] * m[:1, 1:])

    np.testing.assert_allclose(odds(after), odds(first), rtol=1e-9)
