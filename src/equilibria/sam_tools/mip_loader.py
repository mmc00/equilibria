"""Standardized MIP (Input-Output Matrix) loading utilities.

This module provides data structures and functions for loading and validating
Input-Output matrices from various Excel formats.

Example:
    >>> from equilibria.sam_tools.mip_loader import load_mip_excel, MIPConfig
    >>> config = MIPConfig(
    ...     z_sheet="consumo intermedio",
    ...     va_sheet="valor agregado",
    ...     fd_sheet="DF nal",
    ...     imp_sheet="importaciones",
    ... )
    >>> mip = load_mip_excel("bolivia_mip.xlsx", config)
    >>> errors = validate_mip_balances(mip)
    >>> print(f"PIB error: {errors['pib_error']:.2%}")
"""

from __future__ import annotations

import re
import warnings
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from equilibria.babel.har.checks import stop
from equilibria.babel.sam_checks import BALANCE_TOL, SHOWN
from equilibria.sam_tools.balancing import (
    ROUNDING,
    MIPBalanceResult,
    MIPBlocks,
    balance_mip_at_once,
    balance_mip_in_sequence,
)
from equilibria.sam_tools.balancing_methods import (
    GRAS,
    RAS,
    BalancedTable,
    Balancer,
    FilledRAS,
)

Names = Sequence[Any] | pd.Index
_BalanceBlocks = Callable[[MIPBlocks, Balancer, str, int, float], MIPBalanceResult]


_OPTIONS: dict[str, tuple[_BalanceBlocks, Balancer]] = {
    "ras": (balance_mip_in_sequence, RAS()),
    "gras": (balance_mip_in_sequence, GRAS()),
    "sut_ras": (balance_mip_at_once, GRAS()),
    "entropy": (balance_mip_at_once, FilledRAS()),
}


def _some(lines: list[str]) -> list[str]:
    more = len(lines) - SHOWN
    return lines[:SHOWN] + ([f"and {more} more"] if more > 0 else [])


def _name(label: Any) -> str:
    return " ".join(str(label).split()).lower()


def wrong_cells(table: pd.DataFrame) -> list[str]:
    """The cells with something that is not a number. An empty cell is a zero."""
    return _some(
        [
            f"the cell {row} <- {col} is not a number: {value!r}"
            for row, cells in zip(table.index, table.to_numpy(object), strict=True)
            for col, value in zip(table.columns, cells, strict=True)
            if not (isinstance(value, str) and not value.strip())
            and not pd.isna(value)
            and not (
                isinstance(value, (int, float, np.number)) and np.isfinite(float(value))
            )
        ]
    )


def other_order(
    first: Names, second: Names, first_name: str, second_name: str
) -> list[str]:
    """Why two lists of names are not the same accounts in the same order. Two lists with
    no name in common are codes and names, and cannot be compared."""
    if len(first) != len(second):
        return [
            f"{first_name} are {len(first)} and {second_name} are {len(second)}: they "
            "must be the same accounts"
        ]
    a, b = [_name(x) for x in first], [_name(x) for x in second]
    if a == b or not set(a) & set(b):
        return []
    k = next(i for i, (x, y) in enumerate(zip(a, b, strict=True)) if x != y)
    return [
        f"number {k + 1} of {first_name} is {first[k]} and of {second_name} is "
        f"{second[k]}: they must be the same accounts in the same order"
    ]


def repeated_names(names: Names, what: str) -> list[str]:
    """The names that are more than once in ``names``."""
    twice = [str(n) for n, k in Counter(names).items() if k > 1]
    return [f"{what} repeat {', '.join(_some(twice))}"] if twice else []


def warn_unbalanced(filepath: Path, mip: MIPData, stacklevel: int) -> None:
    """Warn with the products and industries that do not balance."""
    problems = mip.unbalanced()
    if problems:
        warnings.warn(
            f"{filepath}: the MIP does not balance; balance it before a model reads it"
            "\n  - " + "\n  - ".join(problems),
            stacklevel=stacklevel + 1,
        )


@dataclass
class MIPData:
    """Data structure for a separated MIP (domestic/imported blocks).

    This class holds the core matrices and vectors of an Input-Output table
    with separation between domestic and imported flows.

    Attributes:
        Z_d: Domestic intermediate consumption matrix (n_products x n_sectors)
        Z_m: Imported intermediate consumption matrix (n_products x n_sectors)
        F_d: Domestic final demand matrix (n_products x n_fd_components)
        F_m: Imported final demand matrix (n_products x n_fd_components)
        VA: Value added matrix (n_va_components x n_sectors)
        X: Total production by sector (n_sectors,)
        M: Total imports by product (n_products,), optional
        sector_names: Names of sectors/industries
        product_names: Names of products (often same as sectors in symmetric MIP)
        fd_components: Names of final demand components (e.g., ["C_hh", "C_gov", ...])
        va_components: Names of value added components (e.g., ["L", "K", "taxes"])

    System of Equations:
        1. Product balance (domestic): X = Z_d @ 1 + F_d @ 1
        2. Import balance: M = Z_m @ 1 + F_m @ 1
        3. Industry balance: X = Z_d.T @ 1 + Z_m.T @ 1 + VA.T @ 1
        4. Aggregate identity: sum(F_d) = sum(VA) + sum(Z_m)
    """

    Z_d: pd.DataFrame
    Z_m: pd.DataFrame
    F_d: pd.DataFrame
    F_m: pd.DataFrame
    VA: pd.DataFrame
    X: pd.Series
    M: pd.Series | None = None
    sector_names: list[str] = field(default_factory=list)
    product_names: list[str] = field(default_factory=list)
    fd_components: list[str] = field(default_factory=list)
    va_components: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        """Derive names from DataFrames if not provided."""
        if not self.sector_names and hasattr(self.Z_d, "columns"):
            self.sector_names = list(self.Z_d.columns)
        if not self.product_names and hasattr(self.Z_d, "index"):
            self.product_names = list(self.Z_d.index)
        if not self.fd_components and hasattr(self.F_d, "columns"):
            self.fd_components = list(self.F_d.columns)
        if not self.va_components and hasattr(self.VA, "index"):
            self.va_components = list(self.VA.index)

    @property
    def n_products(self) -> int:
        """Number of products."""
        return len(self.Z_d)

    @property
    def n_sectors(self) -> int:
        """Number of sectors."""
        return len(self.Z_d.columns)

    @property
    def n_fd_components(self) -> int:
        """Number of final demand components."""
        return len(self.F_d.columns)

    @property
    def n_va_components(self) -> int:
        """Number of value added components."""
        return len(self.VA)

    def to_arrays(self) -> dict[str, np.ndarray]:
        """Convert all DataFrames to numpy arrays.

        Returns:
            Dictionary with keys: Z_d, Z_m, F_d, F_m, VA, X, M (if present)
        """
        result = {
            "Z_d": self.Z_d.values.astype(float),
            "Z_m": self.Z_m.values.astype(float),
            "F_d": self.F_d.values.astype(float),
            "F_m": self.F_m.values.astype(float),
            "VA": self.VA.values.astype(float),
            "X": self.X.values.astype(float),
        }
        if self.M is not None:
            result["M"] = self.M.values.astype(float)
        return result

    def balance_gaps(self) -> pd.DataFrame:
        """What each product and each industry is short of its production ``X``."""
        x = self.X.to_numpy(dtype=float)
        a = self.to_arrays()
        product = x - a["Z_d"].sum(axis=1) - a["F_d"].sum(axis=1)
        industry = x - a["Z_d"].sum(axis=0) - a["Z_m"].sum(axis=0) - a["VA"].sum(axis=0)
        return pd.DataFrame(
            {"product": product, "industry": industry}, index=self.product_names
        )

    def unbalanced(self) -> list[str]:
        """One line per product or industry that is short of its production by more than
        0.01 %."""
        x = self.X.to_numpy(dtype=float)
        gaps = self.balance_gaps()
        off = gaps.abs().gt(BALANCE_TOL * np.abs(x), axis=0)
        return _some(
            [
                f"{side} {name}: {gaps[side].iloc[i]:,.6g} short of its production "
                f"{x[i]:,.6g}"
                for side in gaps
                for i, name in enumerate(gaps.index)
                if off[side].iloc[i]
            ]
        )

    def balance_with(
        self, method: Balancer, *, max_iterations: int = 2000, tolerance: float = 1e-9
    ) -> BalancedTable[MIPData]:
        """A balanced copy: the production, the imports and the value added stay, the
        domestic inputs ``Z_d`` are scaled so that every industry pays its production,
        and the domestic final demand ``F_d`` is what is left of each product. Called by
        ``method.balance(mip)``."""
        return self._balanced(
            balance_mip_in_sequence, method, method.name, max_iterations, tolerance
        )

    def balance_as(
        self, option: str, *, max_iterations: int = 2000, tolerance: float = 1e-9
    ) -> BalancedTable[MIPData]:
        """A balanced copy with an option of ``run_mip_to_sam``. ``ras`` and ``gras``
        scale the inputs and leave the rest to the final demand; ``sut_ras`` (GRAS) and
        ``entropy`` (RAS with the empty cells filled) scale both at the same time."""
        if option not in _OPTIONS:
            raise ValueError(
                f"unknown balancing method {option!r}: use one of {', '.join(_OPTIONS)}"
            )
        run, method = _OPTIONS[option]
        largest = float(np.abs(self.X.to_numpy(dtype=float)).max())
        gap = float(self.balance_gaps().abs().to_numpy().max())
        if gap <= ROUNDING * largest:
            return BalancedTable(self, option, 0, gap, gap)
        if option == "entropy" and any(
            (block.to_numpy(dtype=float) < 0).any() for block in (self.Z_d, self.F_d)
        ):
            raise ValueError(
                "entropy does not keep a negative cell: use gras or sut_ras"
            )
        table = self
        if run is balance_mip_at_once:
            # The final demand must add up to what the industries leave, or the scale
            # would also move what each industry pays.
            left = float((self.VA.to_numpy(dtype=float)).sum() + self.Z_m.values.sum())
            total = self.total_final_demand_domestic()
            if total * left <= 0:
                raise ValueError(
                    f"the final demand adds up to {total:,.6g} and must be {left:,.6g}: "
                    f"{option} cannot scale it"
                )
            table = replace(self, F_d=self.F_d * (left / total))
        done = table._balanced(run, method, option, max_iterations, tolerance)
        return replace(done, gap_before=gap)

    def _balanced(
        self,
        run: _BalanceBlocks,
        method: Balancer,
        name: str,
        max_iterations: int,
        tolerance: float,
    ) -> BalancedTable[MIPData]:
        before = self.balance_gaps()
        blocks = [self.Z_d, self.Z_m, self.F_d, self.F_m, self.VA, self.X]
        largest = float(np.abs(self.X.to_numpy(dtype=float)).max())
        result = run(
            MIPBlocks(*(block.to_numpy(dtype=float) for block in blocks)),
            method,
            name,
            max_iterations,
            max(tolerance, ROUNDING * largest),
        )
        table = replace(
            self,
            Z_d=pd.DataFrame(result.Z_d, self.Z_d.index, self.Z_d.columns),
            F_d=pd.DataFrame(result.F_d, self.F_d.index, self.F_d.columns),
        )
        problems = table.unbalanced()
        if problems:
            raise ValueError(
                f"the MIP does not balance after {name}\n  - " + "\n  - ".join(problems)
            )
        turned = (self.F_d.to_numpy(dtype=float) * result.F_d < 0).any(axis=1)
        if turned.any():
            names = [str(n) for n in self.F_d.index[turned]]
            raise ValueError(
                f"after {name} the final demand changes its sign, because the inputs "
                "take more than the production: "
                + ", ".join(_some(names))
                + ". sut_ras scales both and keeps the signs"
            )
        return BalancedTable(
            table,
            name,
            result.iterations,
            float(before.abs().to_numpy().max()),
            float(table.balance_gaps().abs().to_numpy().max()),
        )

    def total_output(self) -> float:
        """Total gross output (sum of X)."""
        return float(self.X.sum())

    def total_va(self) -> float:
        """Total value added (VAB at basic prices)."""
        return float(self.VA.values.sum())

    def total_imports(self) -> float:
        """Total imports (Z_m + F_m)."""
        return float(self.Z_m.values.sum() + self.F_m.values.sum())

    def total_final_demand_domestic(self) -> float:
        """Total domestic final demand."""
        return float(self.F_d.values.sum())

    def total_final_demand(self) -> float:
        """Total final demand (domestic + imported)."""
        return float(self.F_d.values.sum() + self.F_m.values.sum())


@dataclass
class MIPConfig:
    """Configuration for loading MIP from Excel.

    This class specifies the sheet names and structure of an Excel file
    containing an Input-Output matrix.

    Attributes:
        z_sheet: Sheet name for intermediate consumption matrix
        va_sheet: Sheet name for value added
        fd_sheet: Sheet name for final demand (domestic)
        imp_sheet: Sheet name for imports (optional, for separated MIP)
        fd_imp_sheet: Sheet name for imported final demand (optional)
        header_row: Row index for column headers (0-indexed)
        index_col: Column index for row labels (0-indexed)
        n_products: Number of products (auto-detect if None)
        n_sectors: Number of sectors (auto-detect if None)
        n_fd_cols: Number of final demand columns (auto-detect if None)
        n_va_rows: Number of value added rows (auto-detect if None)
        skip_rows: Rows to skip at top of each sheet
        skip_cols: Columns to skip at left of each sheet
        combined_sheet: If True, all data is in one sheet (legacy format)
        combined_sheet_name: Name of combined sheet (if combined_sheet=True)
    """

    z_sheet: str = "consumo intermedio"
    va_sheet: str = "valor agregado"
    fd_sheet: str = "DF nal"
    imp_sheet: str | None = "importaciones"
    fd_imp_sheet: str | None = "DF imp"
    header_row: int = 0
    index_col: int = 0
    n_products: int | None = None
    n_sectors: int | None = None
    n_fd_cols: int | None = None
    n_va_rows: int | None = None
    skip_rows: int = 0
    skip_cols: int = 0
    combined_sheet: bool = False
    combined_sheet_name: str = "mip"

    @classmethod
    def bolivia_format(cls) -> MIPConfig:
        """Configuration for Bolivia MIP format.

        The Bolivia MIP uses separate sheets for each component.
        """
        return cls(
            z_sheet="consumo intermedio",
            va_sheet="valor agregado",
            fd_sheet="DF nal",
            imp_sheet="importaciones",
            fd_imp_sheet="DF imp",
            n_products=70,
            n_sectors=70,
            n_fd_cols=5,
            n_va_rows=3,
        )

    @classmethod
    def combined_format(cls, sheet_name: str = "mip") -> MIPConfig:
        """Configuration for combined single-sheet MIP format.

        This format has all data in one sheet with structure:
        [Z | F]
        [IMP_Z | IMP_F]
        [VA | 0]
        """
        return cls(
            combined_sheet=True,
            combined_sheet_name=sheet_name,
        )


def load_mip_excel(filepath: Path | str, config: MIPConfig | None = None) -> MIPData:
    """Load MIP from Excel file with flexible configuration.

    This function can handle both separated MIP formats (multiple sheets)
    and combined formats (single sheet with all blocks).

    Args:
        filepath: Path to Excel file
        config: Configuration for loading (auto-detect if None)

    Returns:
        MIPData with all matrices loaded

    Raises:
        FileNotFoundError: If file does not exist
        ValueError: If a sheet is missing, a cell is not a number, or the products and
            the industries are not the same accounts in the same order. A MIP that does
            not balance loads with a warning that names the products and industries.

    Example:
        >>> # Load with auto-detection
        >>> mip = load_mip_excel("mip_bolivia.xlsx")

        >>> # Load with specific config
        >>> config = MIPConfig.bolivia_format()
        >>> mip = load_mip_excel("mip_bolivia.xlsx", config)

        >>> # Load combined format
        >>> config = MIPConfig.combined_format("MIP2023")
        >>> mip = load_mip_excel("mip_single_sheet.xlsx", config)
    """
    filepath = Path(filepath)
    if not filepath.exists():
        raise FileNotFoundError(f"MIP file not found: {filepath}")

    if config is None:
        config = _auto_detect_config(filepath)

    load = _load_combined_mip if config.combined_sheet else _load_separated_mip
    mip = load(filepath, config)
    warn_unbalanced(filepath, mip, stacklevel=2)
    return mip


def _without_totals(table: pd.DataFrame) -> pd.DataFrame:
    totals = {"x", "total"}
    rows = [_name(label) not in totals for label in table.index]
    cols = [_name(label) not in totals for label in table.columns]
    return table.loc[rows, cols]


def _mip_from_blocks(
    filepath: Path,
    Z_d: pd.DataFrame,
    Z_m: pd.DataFrame,
    F_d: pd.DataFrame,
    F_m: pd.DataFrame,
    VA: pd.DataFrame,
) -> MIPData:
    """The MIP, or a ``ValueError`` with what is wrong in the blocks."""
    problems = [
        *repeated_names(Z_d.index, "the products"),
        *repeated_names(Z_d.columns, "the industries"),
        *other_order(Z_d.index, Z_d.columns, "the products", "the industries"),
        *other_order(Z_d.index, F_d.index, "the products", "the final demand"),
        *other_order(Z_d.columns, VA.columns, "the industries", "the value added"),
        *other_order(Z_d.columns, Z_m.columns, "the industries", "the imported inputs"),
        *other_order(Z_d.index, Z_m.index, "the products", "the imports"),
        *other_order(Z_d.index, F_m.index, "the products", "the imported final demand"),
        *other_order(
            F_d.columns, F_m.columns, "the final demands", "the imported ones"
        ),
    ]
    if F_d.shape[1] == 0:
        problems.append("it has no column of final demand")
    if len(VA) == 0:
        problems.append("it has no row of value added")
    for block in (Z_d, Z_m, F_d, F_m, VA):
        problems += wrong_cells(block)
    stop(filepath, problems)

    Z_d, Z_m, F_d, F_m, VA = (
        block.replace(r"^\s*$", np.nan, regex=True).astype(float).fillna(0.0)
        for block in (Z_d, Z_m, F_d, F_m, VA)
    )
    # What each industry pays: X = Z_d' 1 + Z_m' 1 + VA' 1
    costs = [block.to_numpy().sum(axis=0) for block in (Z_d, Z_m, VA)]
    X = pd.Series(sum(costs), index=Z_d.columns, name="X")
    M = pd.Series(
        Z_m.to_numpy().sum(axis=1) + F_m.to_numpy().sum(axis=1),
        index=Z_d.index,
        name="M",
    )
    stop(
        filepath,
        _some([f"the production of {k} is {v:,.6g}" for k, v in X.items() if v < 0]),
    )
    return MIPData(Z_d=Z_d, Z_m=Z_m, F_d=F_d, F_m=F_m, VA=VA, X=X, M=M)


def _auto_detect_config(filepath: Path) -> MIPConfig:
    """Auto-detect MIP format from Excel file."""
    xl = pd.ExcelFile(filepath)
    sheets = xl.sheet_names

    # Check for Bolivia-style separated format
    if "consumo intermedio" in sheets or "DF nal" in sheets:
        return MIPConfig.bolivia_format()

    # Check for common combined sheet names
    for name in ["mip", "MIP", "IO", "matriz"]:
        if name in sheets:
            return MIPConfig.combined_format(name)

    # Default to first sheet as combined
    return MIPConfig.combined_format(sheets[0])


def _load_separated_mip(filepath: Path, config: MIPConfig) -> MIPData:
    """Load MIP from multiple sheets."""
    xl = pd.ExcelFile(filepath)

    # Load intermediate consumption (Z)
    Z_d = pd.read_excel(
        xl,
        sheet_name=config.z_sheet,
        header=config.header_row,
        index_col=config.index_col,
    )

    Z_d = _without_totals(Z_d)

    n_products = config.n_products or len(Z_d)
    n_sectors = config.n_sectors or len(Z_d.columns)

    Z_d = Z_d.iloc[:n_products, :n_sectors]

    # Load value added
    VA = pd.read_excel(
        xl,
        sheet_name=config.va_sheet,
        header=config.header_row,
        index_col=config.index_col,
    )
    VA = _without_totals(VA)
    n_va = config.n_va_rows or len(VA)
    VA = VA.iloc[:n_va, :n_sectors]

    # Load final demand (domestic)
    F_d = pd.read_excel(
        xl,
        sheet_name=config.fd_sheet,
        header=config.header_row,
        index_col=config.index_col,
    )
    F_d = _without_totals(F_d)
    n_fd = config.n_fd_cols or len(F_d.columns)
    F_d = F_d.iloc[:n_products, :n_fd]

    # Load imports if available
    if config.imp_sheet and config.imp_sheet in xl.sheet_names:
        IMP = pd.read_excel(
            xl,
            sheet_name=config.imp_sheet,
            header=config.header_row,
            index_col=config.index_col,
        )
        IMP = _without_totals(IMP)
        # Imports sheet typically has Z_m and F_m combined
        Z_m = IMP.iloc[:n_products, :n_sectors]
        if IMP.shape[1] > n_sectors:
            F_m = IMP.iloc[:n_products, n_sectors : n_sectors + n_fd]
        else:
            F_m = pd.DataFrame(
                np.zeros((n_products, n_fd)),
                index=Z_d.index,
                columns=F_d.columns,
            )
    else:
        Z_m = pd.DataFrame(
            np.zeros((n_products, n_sectors)),
            index=Z_d.index,
            columns=Z_d.columns,
        )
        F_m = pd.DataFrame(
            np.zeros((n_products, n_fd)),
            index=Z_d.index,
            columns=F_d.columns,
        )

    # Load imported final demand if separate sheet
    if config.fd_imp_sheet and config.fd_imp_sheet in xl.sheet_names:
        F_m = pd.read_excel(
            xl,
            sheet_name=config.fd_imp_sheet,
            header=config.header_row,
            index_col=config.index_col,
        )
        F_m = _without_totals(F_m).iloc[:n_products, :n_fd]

    return _mip_from_blocks(filepath, Z_d, Z_m, F_d, F_m, VA)


_VA_WORDS = (
    "remun",
    "excedente",
    "surplus",
    "compensation",
    "impuesto",
    "tax",
    "valor agregado",
    "value added",
)
_IMPORT = re.compile(r"^imp(ort\w*)?[-_ .:]+")


def _load_combined_mip(filepath: Path, config: MIPConfig) -> MIPData:
    """Load MIP from a single combined sheet."""
    df = pd.read_excel(
        filepath,
        sheet_name=config.combined_sheet_name,
        header=config.header_row,
        index_col=config.index_col,
    )

    df = _without_totals(df)

    # [Z (n x n) | F (n x k)]
    # [IMP_Z (n x n) | IMP_F (n x k)]  -- optional
    # [VA (v x n) | 0 (v x k)]
    labels = [_name(label) for label in df.index]
    va_rows = [i for i, name in enumerate(labels) if any(k in name for k in _VA_WORDS)]
    if config.n_va_rows is not None:
        va_start = len(df) - config.n_va_rows
    elif va_rows:
        va_start = va_rows[0]
    else:
        raise ValueError(
            f"{filepath}: no row of value added in the sheet "
            f"{config.combined_sheet_name!r} (a name with one of "
            f"{', '.join(_VA_WORDS)}): give n_va_rows in the MIPConfig"
        )
    imports = [i for i in range(va_start) if _IMPORT.match(labels[i])]
    n_products = config.n_products or (imports[0] if imports else va_start)
    n_sectors = config.n_sectors or n_products
    fd_start = n_sectors
    n_fd = config.n_fd_cols or (df.shape[1] - n_sectors)
    has_imports = va_start > n_products

    problems = repeated_names(labels[:n_products], "the products")
    if has_imports and va_start - n_products != n_products:
        problems.append(
            f"it has {n_products} products and {va_start - n_products} rows between "
            "them and the value added: they must be the imports of each product"
        )
    elif has_imports:
        # imp-agr, importaciones agr: the name of the product is after the prefix.
        names = [_IMPORT.sub("", name) for name in labels[n_products:va_start]]
        problems += other_order(
            labels[:n_products], names, "the products", "the imports"
        )
    lost = df.iloc[va_start:, n_sectors:]
    problems += wrong_cells(lost)
    if not problems and (lost.apply(pd.to_numeric).fillna(0) != 0).any(axis=None):
        problems.append("the value added has numbers in the columns of final demand")
    stop(filepath, problems)

    # Extract blocks
    Z_d = df.iloc[:n_products, :n_sectors].copy()

    if has_imports:
        Z_m = df.iloc[n_products:va_start, :n_sectors].copy()
        Z_m.index = Z_d.index  # Align indices
    else:
        Z_m = pd.DataFrame(
            np.zeros((n_products, n_sectors)),
            index=Z_d.index,
            columns=Z_d.columns,
        )

    F_d = df.iloc[:n_products, fd_start : fd_start + n_fd].copy()

    if has_imports:
        F_m = df.iloc[n_products:va_start, fd_start : fd_start + n_fd].copy()
        F_m.index = F_d.index
    else:
        F_m = pd.DataFrame(
            np.zeros((n_products, n_fd)),
            index=F_d.index,
            columns=F_d.columns,
        )

    VA = df.iloc[va_start:, :n_sectors].copy()
    return _mip_from_blocks(filepath, Z_d, Z_m, F_d, F_m, VA)


def validate_mip_balances(mip: MIPData) -> dict[str, float]:
    """Validate MIP balance constraints and return errors.

    Checks the three fundamental MIP constraints:
    1. Product balance (domestic): X = Z_d @ 1 + F_d @ 1
    2. Industry balance: X = Z_d.T @ 1 + Z_m.T @ 1 + VA.T @ 1
    3. PIB identity: sum(VA) = sum(F_d) - sum(F_m)

    Note: Supply-Demand balance (per product) is NOT checked because
    it is mathematically incompatible with constraints 1-3 when F_m > 0.
    See bolivia_mip_technical_report.md for the proof.

    Args:
        mip: MIPData to validate

    Returns:
        Dictionary with error metrics:
        - product_error_max: Maximum product balance error
        - product_error_mean: Mean product balance error
        - industry_error_max: Maximum industry balance error
        - industry_error_mean: Mean industry balance error
        - pib_error: Absolute PIB identity error
        - pib_error_pct: PIB error as percentage of VA
        - supply_demand_error_max: Max S-D error (informational only)
        - is_balanced: True if all errors below tolerance

    Example:
        >>> mip = load_mip_excel("mip.xlsx")
        >>> errors = validate_mip_balances(mip)
        >>> if errors["is_balanced"]:
        ...     print("MIP is balanced")
        >>> else:
        ...     print(f"PIB error: {errors['pib_error_pct']:.2%}")
    """
    Z_d = mip.Z_d.values.astype(float)
    Z_m = mip.Z_m.values.astype(float)
    F_d = mip.F_d.values.astype(float)
    F_m = mip.F_m.values.astype(float)
    VA = mip.VA.values.astype(float)
    X = mip.X.values.astype(float)

    # 1. Product balance: X = Z_d @ 1 + F_d @ 1
    product_supply = X
    product_demand = Z_d.sum(axis=1) + F_d.sum(axis=1)
    product_error = np.abs(product_supply - product_demand)
    product_error_max = float(product_error.max())
    product_error_mean = float(product_error.mean())

    # 2. Industry balance: X = Z_d.T @ 1 + Z_m.T @ 1 + VA
    industry_output = X
    industry_input = Z_d.sum(axis=0) + Z_m.sum(axis=0) + VA.sum(axis=0)
    industry_error = np.abs(industry_output - industry_input)
    industry_error_max = float(industry_error.max())
    industry_error_mean = float(industry_error.mean())

    # 3. PIB identity: sum(VA) = sum(F_d) - sum(F_m)
    pib_production = float(VA.sum())
    pib_expenditure = float(F_d.sum() - F_m.sum())
    pib_error = abs(pib_production - pib_expenditure)
    pib_error_pct = pib_error / pib_production if pib_production > 0 else 0.0

    # 4. Supply-Demand balance (informational only - NOT a requirement)
    # Supply = X + M, Demand = Z_d.sum(1) + Z_m.sum(1) + F_d.sum(1) + F_m.sum(1)
    supply = X + Z_m.sum(axis=1) + F_m.sum(axis=1)
    demand = Z_d.sum(axis=1) + Z_m.sum(axis=1) + F_d.sum(axis=1) + F_m.sum(axis=1)
    sd_error = np.abs(supply - demand)
    sd_error_max = float(sd_error.max())

    # Determine if balanced (tolerances)
    tol_absolute = 1.0  # 1 USD tolerance
    tol_pib_pct = 0.01  # 1% PIB error

    is_balanced = (
        product_error_max < tol_absolute
        and industry_error_max < tol_absolute
        and pib_error_pct < tol_pib_pct
    )

    return {
        "product_error_max": product_error_max,
        "product_error_mean": product_error_mean,
        "industry_error_max": industry_error_max,
        "industry_error_mean": industry_error_mean,
        "pib_error": pib_error,
        "pib_error_pct": pib_error_pct,
        "supply_demand_error_max": sd_error_max,
        "is_balanced": is_balanced,
        "total_va": pib_production,
        "total_final_demand": float(F_d.sum()),
        "total_imports": float(Z_m.sum() + F_m.sum()),
    }


def mip_summary(mip: MIPData) -> str:
    """Generate a human-readable summary of MIP data.

    Args:
        mip: MIPData to summarize

    Returns:
        Formatted string with MIP statistics
    """
    errors = validate_mip_balances(mip)

    lines = [
        "=" * 60,
        "MIP Summary",
        "=" * 60,
        "",
        "Dimensions:",
        f"  Products:       {mip.n_products}",
        f"  Sectors:        {mip.n_sectors}",
        f"  FD Components:  {mip.n_fd_components} ({', '.join(mip.fd_components[:5])}...)"
        if len(mip.fd_components) > 5
        else f"  FD Components:  {mip.n_fd_components} ({', '.join(mip.fd_components)})",
        f"  VA Components:  {mip.n_va_components} ({', '.join(mip.va_components)})",
        "",
        "Totals:",
        f"  Gross Output (X):     {mip.total_output():,.2f}",
        f"  Value Added (VA):     {mip.total_va():,.2f}",
        f"  Final Demand (F_d):   {mip.total_final_demand_domestic():,.2f}",
        f"  Total Imports (M):    {mip.total_imports():,.2f}",
        f"  Z_d (domestic CI):    {float(mip.Z_d.values.sum()):,.2f}",
        f"  Z_m (imported CI):    {float(mip.Z_m.values.sum()):,.2f}",
        "",
        "Balance Errors:",
        f"  Product balance (max):   {errors['product_error_max']:.2f}",
        f"  Industry balance (max):  {errors['industry_error_max']:.2f}",
        f"  PIB error:               {errors['pib_error']:.2f} ({errors['pib_error_pct']:.2%})",
        f"  S-D error (info only):   {errors['supply_demand_error_max']:.2f}",
        "",
        f"Status: {'BALANCED' if errors['is_balanced'] else 'NOT BALANCED'}",
        "=" * 60,
    ]

    return "\n".join(lines)
