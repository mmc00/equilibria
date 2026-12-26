"""MIP raw SAM support for converting Input-Output tables to SAM format."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from equilibria.babel.har.checks import stop
from equilibria.babel.sam import SAM
from equilibria.sam_tools.aggregation import build_multiindex_labels
from equilibria.sam_tools.balancing_methods import BalancedTable
from equilibria.sam_tools.mip_loader import (
    MIPData,
    other_order,
    repeated_names,
    warn_unbalanced,
    wrong_cells,
)
from equilibria.sam_tools.mip_to_sam_transforms import fd_kind
from equilibria.sam_tools.models import SAMTable


def _norm_text(value: Any) -> str:
    """Normalize text by stripping and collapsing whitespace."""
    return " ".join(str(value).strip().split())


def _norm_text_lower(value: Any) -> str:
    """Normalize text to lowercase."""
    return _norm_text(value).lower()


def _is_numeric(value: Any) -> bool:
    """Check if value is numeric."""
    return isinstance(value, (int, float, np.integer, np.floating))


def _find_data_start(df: pd.DataFrame) -> tuple[int, int]:
    """
    Find the row and column where the MIP data matrix begins.

    Looks for the first row with multiple numeric values and corresponding labels.
    Returns (data_start_row, data_start_col) where data_start_col is the first
    column with numeric data.
    """
    # Look for first row that has text labels in column 0 and numeric data
    for row_idx in range(min(20, len(df))):
        # Check if there's a label in first column
        label_val = df.iat[row_idx, 0]
        if pd.isna(label_val):
            continue

        # Check if this row has numeric data
        has_numbers = False
        first_num_col = -1

        for col_idx in range(1, min(20, len(df.columns))):
            val = df.iat[row_idx, col_idx]
            if _is_numeric(val) and not pd.isna(val):
                if first_num_col < 0:
                    first_num_col = col_idx
                has_numbers = True
                break

        if has_numbers and first_num_col > 0:
            return row_idx, first_num_col

    raise ValueError("Could not find data start in MIP Excel file")


def _extract_labels_from_mip(
    df: pd.DataFrame,
    *,
    data_start_row: int,
    label_col: int,
    va_row_label: str,
    import_row_label: str,
) -> tuple[list[str], int, int]:
    """
    Extract row labels from MIP table.

    Returns:
        - List of commodity/sector labels
        - Row index of VA (Value Added)
        - Row index of imports
    """
    labels: list[str] = []
    va_row_idx: int | None = None
    import_row_idx: int | None = None

    va_lower = _norm_text_lower(va_row_label)
    import_lower = _norm_text_lower(import_row_label)

    for row_idx in range(data_start_row, len(df)):
        label_value = df.iat[row_idx, label_col]
        if pd.isna(label_value):
            break

        label = _norm_text(label_value)
        label_lower = _norm_text_lower(label)

        # Check for special rows
        if va_lower in label_lower or "valor agregado" in label_lower:
            va_row_idx = row_idx
            continue

        if import_lower in label_lower or "importacion" in label_lower:
            import_row_idx = row_idx
            continue

        # Skip total rows
        if label_lower == "total" or label_lower.startswith("total "):
            continue

        if label:
            labels.append(label)

    if not labels:
        raise ValueError("No commodity/sector labels found in MIP")

    if va_row_idx is None:
        raise ValueError(f"VA row not found (looking for '{va_row_label}')")

    return labels, va_row_idx, import_row_idx or -1


def _extract_final_demand_labels(
    df: pd.DataFrame,
    *,
    data_start_row: int,
    data_start_col: int,
    n_sectors: int,
) -> list[str]:
    """
    Extract final demand column labels (HH, GOV, INV, EXP, etc.).
    """
    header_row = data_start_row - 1
    if header_row < 0:
        return []

    fd_labels: list[str] = []
    start_col = data_start_col + n_sectors

    for col_idx in range(start_col, len(df.columns)):
        header_value = df.iat[header_row, col_idx]
        if pd.isna(header_value):
            continue

        label = _norm_text(header_value)
        if not label or _norm_text_lower(label) == "total":
            continue

        fd_labels.append(label)

    return fd_labels


def _parse_mip_raw_matrix(
    input_path: Path,
    sheet_name: str,
    *,
    va_row_label: str = "Valor Agregado",
    import_row_label: str = "Importaciones",
) -> tuple[pd.DataFrame, list[str], list[str], int, int]:
    """
    Parse MIP Excel file into raw DataFrame.

    Returns:
        - Raw DataFrame
        - List of commodity/sector labels
        - List of final demand labels
        - VA row index
        - Import row index
    """
    raw_df = pd.read_excel(input_path, sheet_name=sheet_name, header=None)

    # Find where data starts
    data_start_row, data_start_col = _find_data_start(raw_df)
    label_col = data_start_col - 1

    # Extract labels
    sector_labels, va_row_idx, import_row_idx = _extract_labels_from_mip(
        raw_df,
        data_start_row=data_start_row,
        label_col=label_col,
        va_row_label=va_row_label,
        import_row_label=import_row_label,
    )

    fd_labels = _extract_final_demand_labels(
        raw_df,
        data_start_row=data_start_row,
        data_start_col=data_start_col,
        n_sectors=len(sector_labels),
    )

    return raw_df, sector_labels, fd_labels, va_row_idx, import_row_idx


def _build_mip_sam_matrix(
    raw_df: pd.DataFrame,
    sector_labels: list[str],
    fd_labels: list[str],
    va_row_idx: int,
    import_row_idx: int,
    data_start_row: int,
    data_start_col: int,
) -> pd.DataFrame:
    """
    Build SAM matrix from parsed MIP data.

    Structure:
    - Commodities (rows: sector_labels)
    - VA aggregate (row: "VA-aggregate")
    - Imports (row: "IMP-total" if exists)
    - Final demand columns appended
    """
    n_sectors = len(sector_labels)
    n_fd = len(fd_labels)
    has_imports = import_row_idx >= 0

    # All labels: sectors + VA + imports (if exists) + FD
    all_labels = sector_labels.copy()
    all_labels.append("VA-aggregate")
    if has_imports:
        all_labels.append("IMP-total")
    all_labels.extend(fd_labels)

    n_total = len(all_labels)
    matrix = np.zeros((n_total, n_total), dtype=float)

    # Extract intermediate flows (I×J)
    for i, _ in enumerate(sector_labels):
        row_idx = data_start_row + i
        for j, _ in enumerate(sector_labels):
            col_idx = data_start_col + j
            if row_idx < raw_df.shape[0] and col_idx < raw_df.shape[1]:
                value = raw_df.iat[row_idx, col_idx]
                if _is_numeric(value) and not pd.isna(value):
                    matrix[i, j] = float(value)

    # Extract VA row (VA → J)
    va_target_row = n_sectors
    for j, _ in enumerate(sector_labels):
        col_idx = data_start_col + j
        if va_row_idx < raw_df.shape[0] and col_idx < raw_df.shape[1]:
            value = raw_df.iat[va_row_idx, col_idx]
            if _is_numeric(value) and not pd.isna(value):
                matrix[va_target_row, j] = float(value)

    # Extract imports row (IMP → I) if exists
    if has_imports:
        imp_target_row = n_sectors + 1
        for i, _ in enumerate(sector_labels):
            col_idx = data_start_col + i
            if import_row_idx < raw_df.shape[0] and col_idx < raw_df.shape[1]:
                value = raw_df.iat[import_row_idx, col_idx]
                if _is_numeric(value) and not pd.isna(value):
                    matrix[imp_target_row, i] = float(value)

    # Extract final demand (I → FD)
    fd_start_col = n_sectors + 1 + (1 if has_imports else 0)
    for i, _ in enumerate(sector_labels):
        row_idx = data_start_row + i
        for j, _ in enumerate(fd_labels):
            col_idx = data_start_col + n_sectors + j
            if row_idx < raw_df.shape[0] and col_idx < raw_df.shape[1]:
                value = raw_df.iat[row_idx, col_idx]
                if _is_numeric(value) and not pd.isna(value):
                    matrix[i, fd_start_col + j] = float(value)

    return pd.DataFrame(matrix, index=all_labels, columns=all_labels, dtype=float)


def _wrong_sheet(
    raw_df: pd.DataFrame,
    sectors: list[str],
    fd_labels: list[str],
    va_row: int,
    import_row: int,
    first_row: int,
    first_col: int,
) -> list[str]:
    """Why the cells of the sheet, read by position, are not the ones of the accounts."""
    n, k = len(sectors), len(fd_labels)
    names = [
        _norm_text(v)
        for v in raw_df.iloc[first_row : first_row + n, 0:first_col].iloc[:, -1]
    ]
    if names != sectors:
        return [
            "it has a total, the value added or the imports between its products: the "
            "rows after it would be read as another product"
        ]
    if first_row == 0:
        return ["it has no row with the names of the industries"]
    header = raw_df.iloc[first_row - 1, first_col : first_col + n + k]
    columns = ["" if pd.isna(v) else _norm_text(v) for v in header]
    problems = [
        *repeated_names(sectors, "the products"),
        *other_order(sectors, columns[:n], "the products", "the industries"),
    ]
    if columns[n:] != fd_labels:
        problems.append(
            "it has a total or a column with no name between its final demands"
        )
    if not fd_labels:
        problems.append("it has no column of final demand")
    problems += [
        f"the product {name!r} would be read as final demand of {kind}: rename it"
        for name in sectors
        if (kind := fd_kind(name))
    ]
    kinds = [fd_kind(label) for label in fd_labels]
    problems += [
        f"the final demand {label!r} is not of households, government, investment or "
        "exports: name it with HH, GOV, INV or EXP"
        for label, kind in zip(fd_labels, kinds, strict=True)
        if kind is None
    ]
    problems += [
        f"the final demands {', '.join(same)} are all {kind}: add them into one column"
        for kind in dict.fromkeys(filter(None, kinds))
        if len(same := [x for x, y in zip(fd_labels, kinds, strict=True) if y == kind])
        > 1
    ]
    rows = [*range(first_row, first_row + n), va_row]
    labels = [*sectors, "value added"]
    if import_row >= 0:
        rows.append(import_row)
        labels.append("imports")
    cells = raw_df.iloc[rows, first_col : first_col + n + k]
    cells = cells.set_axis(labels).set_axis([*sectors, *fd_labels], axis=1)
    bad = wrong_cells(cells)
    problems += bad
    if not bad:
        lost = cells.iloc[n:, n:].apply(pd.to_numeric, errors="coerce").fillna(0)
        problems += [
            f"the row of {label} has numbers in the columns of final demand, which the "
            "SAM would lose"
            for label, row in lost.iterrows()
            if (row != 0).any()
        ]
    return problems


class MIPRawSAM(SAM):
    """SAM helper for loading and transforming raw MIP (Input-Output) tables."""

    @classmethod
    def from_mip_excel(
        cls,
        path: Path,
        sheet_name: str = "MIP",
        *,
        va_row_label: str = "Valor Agregado",
        import_row_label: str = "Importaciones",
    ) -> MIPRawSAM:
        """
        Load standard MIP from Excel.

        Expected structure:
        - Rows: Commodities + VA row + Import row (optional)
        - Columns: Sectors + Final demand (HH, GOV, INV, EXP, etc.)

        Args:
            path: Path to Excel file
            sheet_name: Name of sheet containing MIP
            va_row_label: Label to identify Value Added row
            import_row_label: Label to identify imports row

        Returns:
            MIPRawSAM with normalized accounts

        Raises:
            ValueError: If a cell has text, the rows and the columns are not the same
                accounts in the same order, or a final demand is not recognized. A MIP
                that does not balance loads with a warning that names the accounts.
        """
        path = Path(path)

        raw_df, sector_labels, fd_labels, va_row_idx, import_row_idx = (
            _parse_mip_raw_matrix(
                path,
                sheet_name,
                va_row_label=va_row_label,
                import_row_label=import_row_label,
            )
        )

        data_start_row, data_start_col = _find_data_start(raw_df)
        stop(
            path,
            _wrong_sheet(
                raw_df,
                sector_labels,
                fd_labels,
                va_row_idx,
                import_row_idx,
                data_start_row,
                data_start_col,
            ),
        )

        matrix_df = _build_mip_sam_matrix(
            raw_df,
            sector_labels,
            fd_labels,
            va_row_idx,
            import_row_idx,
            data_start_row,
            data_start_col,
        )

        # Build multi-index with RAW category
        labels = list(matrix_df.index)
        multi_index, _ = build_multiindex_labels(labels, category="RAW")

        sam = cls(
            data=pd.DataFrame(
                matrix_df.to_numpy(dtype=float),
                index=multi_index,
                columns=multi_index,
            )
        )
        warn_unbalanced(path, sam.to_mip(), stacklevel=2)
        return sam

    def _blocks(self) -> tuple[list[int], list[int], list[int], list[int]]:
        """Where the sectors, the value added, the imports and the final demand are."""
        labels = [str(label) for _, label in self.row_keys]
        va = labels.index("VA-aggregate")
        imports = [va + 1] if labels[va + 1 : va + 2] == ["IMP-total"] else []
        rest = va + 1 + len(imports)
        return list(range(va)), [va], imports, list(range(rest, len(labels)))

    def to_mip(self) -> MIPData:
        """The blocks of the MIP. The production of an industry is what it pays: inputs,
        value added and imports. Only before the steps that turn it into a SAM."""
        sectors, va, imports, final = self._blocks()
        df = self.to_dataframe()
        df = df.set_axis([label for _, label in df.index])
        df = df.set_axis([label for _, label in df.columns], axis=1)
        Z_d, F_d = df.iloc[sectors, sectors], df.iloc[sectors, final]
        Z_m, VA = df.iloc[imports, sectors], df.iloc[va, sectors]
        F_m = pd.DataFrame(0.0, index=Z_m.index, columns=F_d.columns)
        X = (Z_d.sum() + Z_m.sum() + VA.sum()).rename("X")
        return MIPData(Z_d=Z_d, Z_m=Z_m, F_d=F_d, F_m=F_m, VA=VA, X=X)

    def balance_mip(
        self, option: str, *, max_iterations: int = 2000, tolerance: float = 1e-9
    ) -> BalancedTable[MIPData]:
        """Balance the MIP in place with an option of ``run_mip_to_sam``."""
        done = self.to_mip().balance_as(
            option, max_iterations=max_iterations, tolerance=tolerance
        )
        sectors, _, _, final = self._blocks()
        df = self.to_dataframe()
        df.iloc[sectors, sectors] = done.table.Z_d.to_numpy()
        df.iloc[sectors, final] = done.table.F_d.to_numpy()
        self.replace_dataframe(df)
        return done

    def to_table(
        self,
        *,
        source_path: Path | None = None,
        source_format: str = "mip_raw_excel",
    ) -> SAMTable:
        """Convert to SAMTable with metadata."""
        return SAMTable(
            sam=self,
            source_path=source_path or Path("<memory>"),
            source_format=source_format,
        )
