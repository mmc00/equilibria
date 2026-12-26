"""The social accounting matrix: the one class for every SAM of equilibria (ADR-0016)."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field, model_validator
from typing_extensions import Self

from equilibria.babel.sam_checks import repeated

if TYPE_CHECKING:
    from equilibria.sam_tools.balancing import RASBalanceResult
    from equilibria.sam_tools.balancing_methods import BalancedTable, Balancer

Account = tuple[str, ...]

GDX_ZERO = 1e-14  # rounding dust is not written to a GDX


def _accounts(labels: Iterable[Any]) -> list[Account]:
    return [
        tuple(str(part).strip() for part in label)
        if isinstance(label, tuple)
        else (str(label).strip(),)
        for label in labels
    ]


def _index(accounts: Sequence[Account]) -> pd.Index:
    """Names, or a category and a name when the accounts have them."""
    if all(len(account) == 1 for account in accounts):
        return pd.Index([account[0] for account in accounts], dtype=object)
    return pd.MultiIndex.from_tuples(accounts)


def _stop_at_repeated(accounts: Sequence[Account], side: str) -> None:
    twice = repeated(accounts)
    if twice:
        names = ", ".join(".".join(account) for account in twice)
        raise ValueError(f"the SAM repeats accounts in its {side}: {names}")


class SAM(BaseModel):
    """A square matrix with what each account (column) pays to each account (row).

    An account is a name (``"farm"``) or a category and a name (``("J", "agr")``). With
    the category, a good and a sector can have the same name.

    Attributes:
        data: The matrix, with the accounts in the rows and, in the same order, in the
            columns.
        sets: Groups of accounts. ``AC`` has all of them.
        name: Name of the SAM.
        description: Description of the SAM.

    Example:
        >>> sam = SAM.from_excel("sam.xlsx")
        >>> sam.check_balance()["is_balanced"]
        >>> balanced = GRAS().balance(sam).table
    """

    data: pd.DataFrame = Field(..., description="SAM matrix data")
    sets: dict[str, list[Any]] = Field(
        default_factory=dict, description="Sets from SAM"
    )
    name: str = Field(default="SAM", description="SAM name")
    description: str = Field(default="", description="SAM description")

    model_config = {"arbitrary_types_allowed": True}

    @model_validator(mode="after")
    def _validate(self) -> Self:
        self.replace_dataframe(self.data)
        return self

    # --- where a SAM comes from

    @classmethod
    def from_dataframe(cls, df: pd.DataFrame, name: str = "SAM") -> Self:
        """A SAM from a square DataFrame with the same accounts in rows and columns."""
        return cls(data=df, name=name)

    @classmethod
    def from_matrix(
        cls,
        matrix: np.ndarray,
        row_keys: Sequence[Account],
        col_keys: Sequence[Account],
        name: str = "SAM",
    ) -> Self:
        """A SAM from a matrix. An account only in the rows or only in the columns gets
        the side it does not have, with zeros."""
        if matrix.shape != (len(row_keys), len(col_keys)):
            raise ValueError(
                f"the matrix is {matrix.shape} and the accounts are "
                f"({len(row_keys)}, {len(col_keys)})"
            )
        rows, cols = _accounts(row_keys), _accounts(col_keys)
        _stop_at_repeated(rows, "rows")
        _stop_at_repeated(cols, "columns")
        every = list(dict.fromkeys([*rows, *cols]))
        position = {account: i for i, account in enumerate(every)}
        square = np.zeros((len(every), len(every)), dtype=float)
        square[np.ix_([position[a] for a in rows], [position[a] for a in cols])] = (
            matrix
        )
        index = _index(every)
        return cls(data=pd.DataFrame(square, index=index, columns=index), name=name)

    @classmethod
    def from_excel(
        cls,
        filepath: str | Path,
        sheet_name: str = "SAM",
        index_col: int | list[int] = 0,
        header: int | list[int] = 0,
    ) -> Self:
        """A SAM from a sheet with the accounts in the first column and the first row.

        With a category and a name, ``index_col=[0, 1], header=[0, 1]``.
        """
        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        df = pd.read_excel(
            filepath, sheet_name=sheet_name, index_col=index_col, header=header
        )
        return cls(data=df, name=filepath.stem)

    @classmethod
    def from_gdx(cls, filepath: str | Path, symbol_name: str = "SAM") -> Self:
        """A SAM from a parameter of a GDX file: half of its dimensions are the row
        account and the other half the column account."""
        from equilibria.babel.gdx.reader import read_gdx, read_parameter_values

        filepath = Path(filepath)
        if not filepath.exists():
            raise FileNotFoundError(f"File not found: {filepath}")
        values = read_parameter_values(read_gdx(filepath), symbol_name)
        if not values:
            raise ValueError(f"No SAM records found in GDX: {filepath}")
        dimensions = {len(key) for key in values}
        if any(n == 0 or n % 2 for n in dimensions):
            raise ValueError(
                f"{symbol_name} of {filepath} is not a SAM: it has "
                f"{max(dimensions)} dimensions"
            )
        cells: dict[tuple[Account, Account], float] = {}
        for key, value in values.items():
            labels = _accounts([key])[0]
            half = len(labels) // 2
            cell = (labels[:half], labels[half:])
            cells[cell] = cells.get(cell, 0.0) + float(value)
        rows = list(dict.fromkeys(row for row, _ in cells))
        cols = list(dict.fromkeys(col for _, col in cells))
        row_at = {account: i for i, account in enumerate(rows)}
        col_at = {account: j for j, account in enumerate(cols)}
        matrix = np.zeros((len(rows), len(cols)), dtype=float)
        for (row, col), value in cells.items():
            matrix[row_at[row], col_at[col]] = value
        return cls.from_matrix(matrix, rows, cols, name=filepath.stem)

    # --- the accounts and the cells

    @property
    def row_keys(self) -> list[Account]:
        """The accounts, each as a tuple of its labels."""
        return _accounts(self.data.index)

    @property
    def col_keys(self) -> list[Account]:
        """The accounts of the columns: the same ones, in the same order."""
        return _accounts(self.data.columns)

    @property
    def names(self) -> list[str]:
        """The accounts, each as one name: ``"farm"``, ``"J_agr"``."""
        return ["_".join(account) for account in self.row_keys]

    @property
    def matrix(self) -> np.ndarray:
        """The numbers, without the accounts."""
        matrix = self.data.to_numpy(dtype=float, copy=False)
        matrix.setflags(write=True)
        return matrix

    @property
    def records(self) -> list[tuple[list[str], float]]:
        """The cells that are not zero, as GAMS has them:
        ``(["L", "USK", "J", "AGR"], 10002.0)``."""
        accounts, matrix = self.row_keys, self.matrix
        return [
            ([*accounts[i], *accounts[j]], float(matrix[i, j]))
            for i, j in np.argwhere(matrix != 0.0)
        ]

    def get_value(self, *labels: str) -> float | None:
        """What the column account pays to the row account, or None when it pays nothing:
        ``get_value("farm", "home")``, ``get_value("L", "USK", "J", "AGR")``."""
        size = len(self.row_keys[0]) if len(self.data) else 0
        if len(labels) != 2 * size:
            raise ValueError(f"Expected {2 * size} labels, got {len(labels)}")
        accounts = self.row_keys
        row, col = labels[:size], labels[size:]
        if row not in accounts or col not in accounts:
            return None
        value = float(self.matrix[accounts.index(row), accounts.index(col)])
        return value if value != 0.0 else None

    def get_submatrix(self, rows: list[Any], cols: list[Any]) -> pd.DataFrame:
        """The part of the matrix with these row and column accounts."""
        return self.data.loc[rows, cols]

    def to_dataframe(self) -> pd.DataFrame:
        """A copy of the matrix."""
        return self.data.copy()

    def replace_dataframe(self, frame: pd.DataFrame) -> None:
        """Put another matrix in this SAM, with its accounts."""
        if frame.ndim != 2 or frame.shape[0] != frame.shape[1]:
            raise ValueError(f"SAM must be square, got {frame.shape}")
        rows, cols = _accounts(frame.index), _accounts(frame.columns)
        _stop_at_repeated(rows, "rows")
        _stop_at_repeated(cols, "columns")
        if set(rows) != set(cols):
            only = sorted(set(rows) ^ set(cols))
            raise ValueError(
                "the rows and the columns of a SAM are the same accounts; only on one "
                "side: " + ", ".join(".".join(account) for account in only)
            )
        df = frame.copy().astype(float)
        if rows != cols:
            position = {account: j for j, account in enumerate(cols)}
            df = df.iloc[:, [position[account] for account in rows]]
        index = _index(rows)
        self.data = df.set_axis(index, axis=0).set_axis(index, axis=1)
        self.sets = {**self.sets, "AC": index.tolist()}

    def update_matrix(self, matrix: np.ndarray) -> None:
        """Put other numbers in the same accounts."""
        self.replace_dataframe(
            pd.DataFrame(matrix, index=self.data.index, columns=self.data.columns)
        )

    # --- sets

    def get_set(self, name: str) -> list[Any] | None:
        """The accounts of a set, or None when there is no such set."""
        return self.sets.get(name)

    def extract_sets(self, mapping: dict[str, list[str]]) -> None:
        """Make sets with the accounts whose name starts with one of the prefixes.

        Example:
            >>> sam.extract_sets({"J": ["sec_"], "H": ["hh_"]})
        """
        accounts = list(zip(self.data.index.tolist(), self.row_keys, strict=True))
        for set_name, prefixes in mapping.items():
            self.sets[set_name] = [
                label
                for prefix in prefixes
                for label, key in accounts
                if key[-1].startswith(prefix)
            ]

    # --- balance

    def check_balance(self, tolerance: float = 1e-6) -> dict[str, Any]:
        """Whether each account receives what it pays, and the ones that do not."""
        row_sums = self.data.sum(axis=1)
        col_sums = self.data.sum(axis=0)
        differences = row_sums - col_sums
        max_diff = float(differences.abs().max()) if len(differences) else 0.0
        return {
            "is_balanced": bool(max_diff <= tolerance),
            "max_difference": max_diff,
            "tolerance": tolerance,
            "unbalanced_accounts": differences[differences.abs() > tolerance].to_dict(),
            "total_row_sum": float(row_sums.sum()),
            "total_col_sum": float(col_sums.sum()),
        }

    def balance_with(
        self, method: Balancer, *, max_iterations: int = 2000, tolerance: float = 1e-9
    ) -> BalancedTable[Self]:
        """A balanced copy: each account ends with the average of what it receives and
        what it pays. Called by ``method.balance(sam)``."""
        from equilibria.sam_tools.balancing import RASBalancer
        from equilibria.sam_tools.checks import require_balanced

        result = RASBalancer().balance_dataframe(
            self.to_dataframe(),
            max_iterations=max_iterations,
            tolerance=tolerance,
            method=method,
        )
        require_balanced(result.matrix, method.name)
        table = self.model_copy()
        table.replace_dataframe(result.matrix)
        return result.as_table(table)

    def balance_ras(
        self,
        *,
        ras_type: str = "arithmetic",
        tolerance: float = 1e-9,
        max_iterations: int = 2000,
    ) -> RASBalanceResult:
        """Balance the SAM in place; one that still does not balance is a ``ValueError``."""
        from equilibria.sam_tools.balancing import RASBalancer
        from equilibria.sam_tools.checks import require_balanced

        result = RASBalancer().balance_dataframe(
            self.to_dataframe(),
            ras_type=ras_type,
            tolerance=tolerance,
            max_iterations=max_iterations,
        )
        require_balanced(result.matrix, "balance_ras")
        self.replace_dataframe(result.matrix)
        return result

    def aggregate(self, mapping_path: Path) -> Self:
        """Add up accounts, in place, with a sheet that says where each one goes."""
        from equilibria.sam_tools.aggregation import aggregate_dataframe, load_mapping

        mapping, ordered = load_mapping(mapping_path)
        aggregated = aggregate_dataframe(self.to_dataframe(), mapping, ordered)
        keys = self.row_keys
        category = keys[0][:-1] if keys else ("RAW",)
        index = _index([(*category, str(label)) for label in aggregated.index])
        self.replace_dataframe(
            pd.DataFrame(aggregated.to_numpy(dtype=float), index=index, columns=index)
        )
        return self

    # --- where a SAM goes

    def summary(self) -> dict[str, Any]:
        """Return summary statistics of the SAM."""
        validation = self.check_balance()
        return {
            "name": self.name,
            "description": self.description,
            "shape": self.data.shape,
            "accounts": len(self.data),
            "total_value": self.data.sum().sum(),
            "is_balanced": validation["is_balanced"],
            "max_difference": validation["max_difference"],
            "sets": {k: len(v) for k, v in self.sets.items()},
        }

    def to_excel(self, filepath: str | Path, sheet_name: str = "SAM") -> None:
        """Write the matrix to an Excel sheet."""
        self.data.to_excel(Path(filepath), sheet_name=sheet_name)

    def to_gdx(self, filepath: str | Path, symbol_name: str = "SAM") -> int:
        """Write the cells to a parameter of a GDX file, without the zeros, and return
        how many there are."""
        from equilibria.babel.gdx.symbols import Parameter
        from equilibria.babel.gdx.writer import write_gdx

        dimensions = 2 * len(self.row_keys[0])
        records = [(k, v) for k, v in self.records if abs(v) > GDX_ZERO]
        write_gdx(
            str(filepath),
            [
                Parameter(
                    name=symbol_name,
                    dimensions=dimensions,
                    domain=["*"] * dimensions,
                    records=records,
                )
            ],
        )
        return len(records)

    def to_dict(self) -> dict[str, Any]:
        """Convert SAM to dictionary."""
        return {
            "name": self.name,
            "description": self.description,
            "data": self.data.to_dict(),
            "sets": self.sets,
        }

    def __repr__(self) -> str:
        shape = self.data.shape
        sets_info = ", ".join(f"{k}({len(v)})" for k, v in self.sets.items())
        return f"SAM '{self.name}': {shape[0]}x{shape[1]}, sets: {sets_info}"
