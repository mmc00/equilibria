"""The raw IEEM workbook: what stops the load, what only warns, and the balancing step
(MAR-330)."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tests.sam_tools.fixtures import IEEM_RAW_GROUPS, write_sample_ieem_raw_excel

from equilibria.sam_tools.balancing import RASBalancer
from equilibria.sam_tools.checks import unbalanced_accounts
from equilibria.sam_tools.ieem_raw_excel import IEEMRawSAM
from equilibria.sam_tools.ieem_to_pep_transformations import balance_sam_ras

LABELS = [label for _, label in IEEM_RAW_GROUPS]
FIRST = 4  # row of the first account, and 3 is its first column
Sheet = pd.DataFrame


def balanced() -> np.ndarray:
    """Ten accounts that balance, with the size of a national SAM and a fall in stocks."""
    m = np.zeros((10, 10))
    m[0, 1] = 90.0  # activities sell
    m[1, 0], m[3, 0] = 40.0, 50.0  # and pay inputs and factors
    m[4, 3] = 50.0  # households get the income
    m[1, 4], m[8, 4] = 45.0, 5.0  # consume and save
    m[9, 8] = 5.0
    m[1, 9] = 10.0
    m[2, 9] = -5.0  # an account with a negative total: the fall in stocks
    m[1, 2] = -5.0
    return m * 1e6 / 3.0


@pytest.fixture
def load(tmp_path: Path) -> Callable[..., IEEMRawSAM]:
    def run(edit: Callable[[Sheet], Sheet | None] | None = None, **kw) -> IEEMRawSAM:  # noqa: ANN003
        path = tmp_path / "raw.xlsx"
        write_sample_ieem_raw_excel(path, kw.get("matrix", balanced()))
        sheet = pd.read_excel(path, sheet_name="MCS2016", header=None).astype(object)
        for k, label in enumerate(LABELS):
            sheet.iat[FIRST - 1, 3 + k] = label
        if edit is not None:
            changed = edit(sheet)
            sheet = sheet if changed is None else changed
        sheet.to_excel(path, sheet_name="MCS2016", index=False, header=False)
        return IEEMRawSAM.from_ieem_excel(path)

    return run


def put(row: int, col: int, value: object) -> Callable[[Sheet], None]:
    def edit(sheet: Sheet) -> None:
        sheet.iat[row, col] = value

    return edit


def test_a_good_workbook_loads_without_a_warning(load) -> None:  # noqa: ANN001
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        sam = load()
    np.testing.assert_allclose(sam.to_dataframe().to_numpy(), balanced())


@pytest.mark.parametrize("text", ["n.d.", "1,200", "-"])
def test_text_in_a_cell_stops(load, text: str) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="com_agr <- hh is not a number") as error:
        load(put(FIRST + 1, 3 + 4, text))
    assert repr(text) in str(error.value)
    assert "raw.xlsx" in str(error.value)


def test_columns_in_another_order_stop(load) -> None:  # noqa: ANN001
    def swap(sheet: Sheet) -> None:
        sheet.iat[FIRST - 1, 3], sheet.iat[FIRST - 1, 4] = LABELS[1], LABELS[0]

    with pytest.raises(ValueError, match="column 1 is com_agr and row 1 is act_agr"):
        load(swap)


def test_a_sheet_without_column_names_loads(load) -> None:  # noqa: ANN001
    def clear(sheet: Sheet) -> None:
        sheet.iloc[FIRST - 1, :] = np.nan

    load(clear)


def _with_row(sheet: Sheet, at: int, label: object) -> Sheet:
    row = pd.DataFrame([[np.nan] * sheet.shape[1]], columns=sheet.columns, dtype=object)
    row.iat[0, 2] = label
    return pd.concat([sheet.iloc[:at], row, sheet.iloc[at:]], ignore_index=True)


def test_an_empty_row_inside_a_group_stops(load) -> None:  # noqa: ANN001
    def edit(sheet: Sheet) -> Sheet:
        sheet = _with_row(sheet, FIRST + 1, "act_min")
        return _with_row(sheet, FIRST + 1, np.nan)

    with pytest.raises(ValueError, match="'activities' has an empty row"):
        load(edit)


def test_an_account_twice_in_a_group_stops(load) -> None:  # noqa: ANN001
    with pytest.raises(ValueError, match="'activities' repeats act_agr"):
        load(lambda sheet: _with_row(sheet, FIRST + 1, "act_agr"))


def test_a_sam_out_of_balance_loads_and_warns(load) -> None:  # noqa: ANN001
    matrix = balanced()
    matrix[1, 4] *= 1.01
    with pytest.warns(UserWarning, match="commodities: com_agr does not balance"):
        load(matrix=matrix)


def test_balancing_leaves_a_balanced_sam_alone(load) -> None:  # noqa: ANN001
    """The totals differ in their last digits, more than the tolerance of 1e-9. RAS took
    that as a gap and, with negative cells, made it grow."""
    matrix = balanced()
    matrix[1, 4] += 1e-7
    sam = load(matrix=matrix)
    before = sam.to_dataframe().to_numpy(copy=True)
    details = balance_sam_ras(sam, {})
    assert details["max_diff_before"] > 1e-9
    assert details["converged"]
    assert details["iterations"] == 0
    np.testing.assert_array_equal(sam.to_dataframe().to_numpy(), before)


def test_a_sam_with_negative_cells_is_balanced() -> None:
    rng = np.random.default_rng(0)
    matrix = 1e6 * rng.random((8, 8))
    matrix[2, 5], matrix[6, 5], matrix[3, 1] = -3e5, -2e5, -1e5
    result = RASBalancer().balance_dataframe(pd.DataFrame(matrix), max_iterations=2000)
    after = result.matrix
    assert result.max_diff_before > 1e5
    assert result.converged
    assert not unbalanced_accounts(after)
    np.testing.assert_array_equal(np.sign(after.to_numpy()), np.sign(matrix))
    np.testing.assert_allclose(after.sum(axis=1), result.target_totals, rtol=1e-9)


def test_without_negative_cells_the_result_is_the_one_of_ras() -> None:
    matrix = np.random.default_rng(1).random((6, 6))
    target = (matrix.sum(axis=0) + matrix.sum(axis=1)) / 2
    result = RASBalancer().balance_dataframe(pd.DataFrame(matrix), max_iterations=2000)
    ras = matrix.copy()
    for _ in range(2000):
        ras *= (target / ras.sum(axis=1))[:, None]
        ras *= target / ras.sum(axis=0)
    np.testing.assert_allclose(result.matrix.to_numpy(), ras, rtol=1e-8)


@pytest.mark.filterwarnings("ignore:.*does not balance")
def test_a_sam_that_cannot_be_balanced_stops(load) -> None:  # noqa: ANN001
    matrix = balanced()
    matrix[5, 1] = 1e6  # enterprises receive and never pay
    with pytest.raises(ValueError, match="does not balance after balance_ras") as error:
        balance_sam_ras(load(matrix=matrix), {})
    assert "firm does not balance" in str(error.value)
