"""What a SAM table must satisfy when it is read from a raw workbook and after it is
balanced (MAR-330)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from equilibria.babel.sam_checks import unbalanced


def _account(label: Any) -> tuple[str, ...]:
    return tuple(map(str, label)) if isinstance(label, tuple) else (str(label),)


def unbalanced_accounts(table: pd.DataFrame) -> list[str]:
    """One line per account that does not balance (0.01 % of the account)."""
    rows = [_account(label) for label in table.index]
    cols = [_account(label) for label in table.columns]
    values = table.to_numpy(dtype=float)
    return unbalanced(
        {
            (*row, *col): values[i, j]
            for i, row in enumerate(rows)
            for j, col in enumerate(cols)
            if values[i, j] != 0.0
        }
    )


def require_balanced(table: pd.DataFrame, after: str) -> None:
    """Raise a ``ValueError`` when ``after`` a step the SAM does not balance."""
    problems = unbalanced_accounts(table)
    if problems:
        raise ValueError(
            f"the SAM does not balance after {after}\n  - " + "\n  - ".join(problems)
        )
