"""Read a SAM from an Excel sheet with the accounts in several header rows and columns,
as GDXXRW does with ``Rdim`` and ``Cdim``."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from equilibria.babel.har.checks import stop
from equilibria.babel.sam import SAM, Account
from equilibria.babel.sam_checks import repeated, unbalanced

# A cell this small is rounding of the sheet, not a flow.
ZERO = 1e-10


class SAMSheet:
    """The parts of a sheet with a SAM: where the numbers start, the accounts of the rows
    and the columns, and the matrix as it is written.

    ``labels`` is how many labels an account has: 2 for a category and a name.
    """

    def __init__(
        self,
        filepath: str | Path,
        sheet_name: str = "SAM",
        *,
        labels: int = 2,
        data_start_row: int | None = None,
        data_start_col: int | None = None,
        **pandas_kwargs: Any,
    ) -> None:
        self.labels = labels
        self.raw_df = pd.read_excel(
            Path(filepath), sheet_name=sheet_name, header=None, **pandas_kwargs
        )
        if data_start_row is None or data_start_col is None:
            data_start_row, data_start_col = self._detect_boundaries(self.raw_df)
        self.data_start_row, self.data_start_col = data_start_row, data_start_col
        df = self.raw_df
        self.row_keys = self._keys(
            [df.iloc[i, :labels] for i in range(data_start_row, len(df))]
        )
        self.col_keys = self._keys(
            [
                df.iloc[data_start_row - labels : data_start_row, j]
                for j in range(data_start_col, len(df.columns))
            ]
        )
        end_row = min(data_start_row + len(self.row_keys), len(df))
        end_col = min(data_start_col + len(self.col_keys), len(df.columns))
        self.cells = (
            df.iloc[data_start_row:end_row, data_start_col:end_col].fillna(0).values
        )

    @staticmethod
    def _keys(headers: list[pd.Series]) -> list[Account]:
        keys = [
            tuple(str(v).strip() if pd.notna(v) else "" for v in header)
            for header in headers
        ]
        return [key for key in keys if any(key)]  # not the empty rows

    def _detect_boundaries(self, df: pd.DataFrame) -> tuple[int, int]:
        """Detect where data starts in the Excel file.

        Returns:
            (data_start_row, data_start_col)
        """
        # Find first row that looks like a SAM record key:
        # col A = account category and col B = account element.
        valid_cats = {"ag", "agents", "i", "j", "k", "l", "x", "oth", "marg"}
        data_start_row = 0
        for i in range(len(df)):
            c0 = str(df.iloc[i, 0]).strip().lower() if pd.notna(df.iloc[i, 0]) else ""
            c1 = str(df.iloc[i, 1]).strip() if pd.notna(df.iloc[i, 1]) else ""
            if c0 in valid_cats and c1:
                data_start_row = i
                break

        # Data starts after header rows (one per label of an account)
        data_start_row = max(data_start_row, self.labels)

        # Data columns start immediately after row index dimensions.
        # For PEP (two labels), row headers are in columns 0..1 and data starts at 2.
        data_start_col = self.labels

        return data_start_row, data_start_col


def _wrong_cells(sheet: SAMSheet) -> list[str]:
    """Accounts that appear twice (the second would replace the first) and cells with
    text."""
    problems = []
    rows, cols = sheet.row_keys, sheet.col_keys
    for side, labels in (("rows", rows), ("columns", cols)):
        twice = repeated(tuple(e.upper() for e in label) for label in labels)
        if twice:
            names = ", ".join(".".join(label) for label in twice)
            problems.append(f"the {side} repeat {names}")
    for (i, j), value in np.ndenumerate(sheet.cells):
        try:
            float(value)
        except (TypeError, ValueError):
            cell = f"{'.'.join(rows[i])} <- {'.'.join(cols[j])}"
            problems.append(f"the cell {cell} is not a number: {value!r}")
    return problems


def load_sam_4d(
    filepath: str | Path,
    sheet_name: str = "SAM",
    *,
    labels: int = 2,
    check: bool = True,
    **kwargs: Any,
) -> SAM:
    """Read a SAM whose accounts have a category and a name, as the ``SAM(*,*,*,*)`` of
    GAMS.

    Args:
        filepath: Path to Excel file
        sheet_name: Sheet with the SAM
        labels: How many labels an account has (header columns, and header rows)
        check: Stop with an error when an account does not balance (default: True).
            False is for a raw SAM that is going to be balanced.
        **kwargs: ``data_start_row`` and ``data_start_col`` when the matrix is not where
            it is expected, or arguments of ``pandas.read_excel``

    Example:
        >>> sam = load_sam_4d("SAM-V2_0.xls")
        >>> sam.get_value("L", "USK", "J", "AGR")
    """
    path = Path(filepath)
    sheet = SAMSheet(path, sheet_name, labels=labels, **kwargs)
    stop(path, _wrong_cells(sheet))
    cells = sheet.cells.astype(float)
    cells[np.abs(cells) < ZERO] = 0.0
    sam = SAM.from_matrix(cells, sheet.row_keys, sheet.col_keys, name=path.stem)
    if check:
        stop(path, unbalanced({tuple(key): value for key, value in sam.records}))
    return sam
