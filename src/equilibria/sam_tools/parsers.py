"""SAM parsers and exporters."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from equilibria.babel.sam import SAM
from equilibria.sam_tools.enums import SAMFormat
from equilibria.sam_tools.ieem_raw_excel import IEEMRawSAM, load_ieem_raw_excel_table
from equilibria.sam_tools.models import SAMTable
from equilibria.templates.pep_sam_compat import load_sam_grid

# Keep module attribute for test monkeypatch usage.
_ = IEEMRawSAM


def _normalize_format(fmt: str | SAMFormat) -> SAMFormat:
    """Normalize any format token into the canonical ``SAMFormat`` enum."""
    if isinstance(fmt, SAMFormat):
        return fmt
    return SAMFormat.from_alias(fmt)


def _load_from_excel(path: Path) -> SAMTable:
    """Load a canonical Excel SAM grid into a ``SAMTable``."""
    grid = load_sam_grid(path)
    sam = SAM.from_matrix(
        grid.matrix.copy().astype(float), grid.row_keys, grid.col_keys
    )
    return SAMTable(
        sam=sam,
        source_path=path,
        source_format=SAMFormat.EXCEL.value,
        raw_df=grid.raw_df,
        data_start_row=grid.data_start_row,
        data_start_col=grid.data_start_col,
    )


def _load_from_gdx(path: Path) -> SAMTable:
    """Load the ``SAM`` parameter of a GDX file."""
    return SAMTable(
        sam=SAM.from_gdx(path),
        source_path=path,
        source_format=SAMFormat.GDX.value,
    )


def parse_table(
    path: Path,
    fmt: str | SAMFormat,
    options: dict[str, Any] | None = None,
) -> SAMTable:
    """Load one SAM table from file according to the selected format."""
    if not path.exists():
        raise FileNotFoundError(f"Input SAM not found: {path}")

    try:
        format_enum = _normalize_format(fmt)
    except ValueError as exc:
        raise ValueError(f"Unsupported input format: {fmt}") from exc
    opts = options or {}

    if format_enum == SAMFormat.EXCEL:
        return _load_from_excel(path)
    if format_enum == SAMFormat.GDX:
        return _load_from_gdx(path)
    if format_enum == SAMFormat.IEEM_RAW_EXCEL:
        return load_ieem_raw_excel_table(
            input_path=path,
            sheet_name=str(opts.get("sheet_name", "MCS2016")),
            group_order=tuple(opts["group_order"])
            if isinstance(opts.get("group_order"), (list, tuple))
            else None,
            group_aliases=opts.get("group_aliases")
            if isinstance(opts.get("group_aliases"), dict)
            else None,
            group_col=int(opts["group_col"]) if "group_col" in opts else None,
            label_col=int(opts["label_col"]) if "label_col" in opts else None,
            data_start_col=int(opts["data_start_col"])
            if "data_start_col" in opts
            else None,
        )

    raise ValueError(f"Unsupported input format: {fmt}")


def _write_excel_preserving_layout(table: SAMTable, output_path: Path) -> None:
    """Write table values into the original Excel layout when available."""
    if (
        table.raw_df is None
        or table.data_start_row is None
        or table.data_start_col is None
    ):
        raise ValueError("No original Excel layout available")

    out_df = table.raw_df.copy()
    n_rows, n_cols = table.matrix.shape
    for i in range(n_rows):
        for j in range(n_cols):
            out_df.iat[table.data_start_row + i, table.data_start_col + j] = float(
                table.matrix[i, j]
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        out_df.to_excel(writer, sheet_name="SAM", index=False, header=False)


def _write_excel_canonical(table: SAMTable, output_path: Path) -> None:
    """Write table in the SAM layout, with a header for each label of an account."""
    accounts, matrix = table.row_keys, table.matrix
    labels = len(accounts[0])  # one, or a category and a name
    size = labels + len(accounts)
    grid = np.full((size, size), "", dtype=object)
    for i, account in enumerate(accounts):
        grid[:labels, labels + i] = account
        grid[labels + i, :labels] = account
        for j in range(len(accounts)):
            grid[labels + i, labels + j] = float(matrix[i, j])

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        pd.DataFrame(grid).to_excel(writer, sheet_name="SAM", index=False, header=False)


def _write_table_to_excel(table: SAMTable, output_path: Path) -> None:
    """Dispatch Excel writer based on whether original layout metadata exists."""
    if (
        table.raw_df is not None
        and table.data_start_row is not None
        and table.data_start_col is not None
        and table.data_start_row + table.matrix.shape[0] <= table.raw_df.shape[0]
        and table.data_start_col + table.matrix.shape[1] <= table.raw_df.shape[1]
    ):
        _write_excel_preserving_layout(table, output_path)
    else:
        _write_excel_canonical(table, output_path)


def export_table(
    table: SAMTable,
    output_path: Path,
    output_format: str | SAMFormat,
    output_symbol: str,
) -> dict[str, Any]:
    """Write one SAM table to disk in Excel or GDX format."""
    try:
        format_enum = _normalize_format(output_format)
    except ValueError as exc:
        raise ValueError(f"Unsupported output format: {output_format}") from exc
    if format_enum == SAMFormat.EXCEL:
        _write_table_to_excel(table, output_path)
        return {"format": SAMFormat.EXCEL.value}

    if format_enum == SAMFormat.GDX:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        records = table.sam.to_gdx(output_path, output_symbol)
        return {
            "format": SAMFormat.GDX.value,
            "records": records,
            "symbol": output_symbol,
        }

    raise ValueError(f"Unsupported output format: {output_format}")


def parse_sam(
    path: Path | str,
    fmt: str | SAMFormat,
    options: dict[str, Any] | None = None,
) -> SAM:
    """Parse one SAM and return only the core ``SAM`` object."""
    table = parse_table(Path(path), fmt, options=options)
    return table.sam


def export_sam(
    sam: SAM,
    output_path: Path | str,
    *,
    output_format: str | SAMFormat = SAMFormat.EXCEL,
    output_symbol: str = "SAM",
) -> dict[str, Any]:
    """Export one ``SAM`` to disk in Excel or GDX format."""
    table = SAMTable(
        sam=sam,
        source_path=Path("<memory>"),
        source_format=str(_normalize_format(output_format).value),
    )
    return export_table(
        table=table,
        output_path=Path(output_path),
        output_format=output_format,
        output_symbol=output_symbol,
    )
