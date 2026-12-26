"""PEP data loaders and utilities.

This module provides data loading functionality for PEP model data,
including SAM and parameter files with multi-dimensional support.
"""

from pathlib import Path
from typing import Any

import pandas as pd

from equilibria.babel import SAM
from equilibria.babel.sam_loader import load_sam_4d


def load_pep_sam(
    filepath: Path | str | None = None,
    *,
    check: bool = True,
    **kwargs: Any,
) -> SAM:
    """Read a SAM of PEP from an Excel sheet. Its accounts have a category and a name.

    Args:
        filepath: Path to SAM Excel file (default: SAM-V2_0.xls in package)
        check: Stop with an error when an account does not balance (default: True).
            False is for a raw SAM that is going to be balanced.
        **kwargs: Additional arguments of ``load_sam_4d``

    Example:
        >>> sam = load_pep_sam()
        >>> sam.data.loc["L", "J"]  # wages by sector
        >>> sam.get_value("L", "USK", "J", "AGR")
        >>> sam.records  # the cells as GAMS has them
    """
    if filepath is None:
        # Use default SAM file from package
        filepath = Path(__file__).parent / "SAM-V2_0.xls"
    else:
        filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"SAM file not found: {filepath}")

    return load_sam_4d(filepath, check=check, **kwargs)


def load_default_pep_sam() -> SAM:
    """Load the canonical PEP SAM (SAM-V2_0.xlsx) included in the reference data."""
    return load_pep_sam(
        Path(__file__).resolve().parents[2]
        / "reference"
        / "pep2"
        / "data"
        / "SAM-V2_0.xlsx"
    )


def load_pep_parameters(filepath: Path | str) -> dict[str, Any]:
    """Load PEP parameters from Excel file.

    Args:
        filepath: Path to VAL_PAR Excel file

    Returns:
        Dictionary of parameter name -> values
    """
    filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"Parameter file not found: {filepath}")

    # Load all sheets
    excel = pd.ExcelFile(filepath)
    parameters = {}

    for sheet_name in excel.sheet_names:
        df = pd.read_excel(filepath, sheet_name=sheet_name)
        parameters[sheet_name] = df

    return parameters


def get_sam_indices_mapping(filepath: Path | str | None = None) -> dict[str, list[str]]:
    """Extract dimension indices mapping from SAM Excel file.

    This function extracts the ordered element lists for each dimension
    from the SAM Excel file, which can be used to remap GDX indices.

    The mapping follows GDXXRW format with Rdim=2 Cdim=2:
    - dim1: Row dimension 1 (categories: L, K, AG, J, I, X, OTH)
    - dim2: Row dimension 2 (elements: USK, SK, CAP, LAND, etc.)
    - dim3: Column dimension 1 (categories: L, K, AG, J, I, X, OTH)
    - dim4: Column dimension 2 (elements: USK, SK, CAP, LAND, etc.)

    Args:
        filepath: Path to SAM Excel file (default: SAM-V2_0.xls in package)

    Returns:
        Dictionary mapping dimension names to ordered element lists.
        Example:
        {
            "dim1": ["L", "K", "AG", "J", "I", "X", "OTH"],
            "dim2": ["USK", "SK", "CAP", "LAND", "HRP", ...],
            "dim3": ["L", "K", "AG", "J", "I", "X", "OTH"],
            "dim4": ["USK", "SK", "CAP", "LAND", "HRP", ...],
        }

    Example:
        >>> mapping = get_sam_indices_mapping("SAM-V2_0.xls")
        >>> print(mapping["dim1"])
        ['L', 'K', 'AG', 'J', 'I', 'X', 'OTH']
        >>>
        >>> # Use with GDX reader
        >>> gdx_data = read_gdx("SAM-V2_0.gdx")
        >>> sam = read_parameter_values(
        ...     gdx_data, "SAM",
        ...     rdim=2, cdim=2,
        ...     indices_mapping=mapping
        ... )
    """
    if filepath is None:
        filepath = Path(__file__).parent / "SAM-V2_0.xls"
    else:
        filepath = Path(filepath)

    if not filepath.exists():
        raise FileNotFoundError(f"SAM file not found: {filepath}")

    # Read Excel
    df = pd.read_excel(filepath, header=None)

    # Extract dimensions based on GDXXRW Rdim=2 Cdim=2
    # Row dim 1: row 3 (index 3), starting from column 2
    row_dim1 = []
    for col in range(2, len(df.columns)):
        val = df.iloc[3, col]
        if pd.notna(val) and val not in row_dim1:
            row_dim1.append(str(val))

    # Row dim 2: row 4 (index 4), starting from column 2
    row_dim2 = []
    for col in range(2, len(df.columns)):
        val = df.iloc[4, col]
        if pd.notna(val) and val not in row_dim2:
            row_dim2.append(str(val))

    # Col dim 1: column 0, starting from row 5
    col_dim1 = []
    for row in range(5, len(df)):
        val = df.iloc[row, 0]
        if pd.notna(val) and val not in col_dim1:
            col_dim1.append(str(val))

    # Col dim 2: column 1, starting from row 5
    col_dim2 = []
    for row in range(5, len(df)):
        val = df.iloc[row, 1]
        if pd.notna(val) and val not in col_dim2:
            col_dim2.append(str(val))

    return {
        "dim1": row_dim1,
        "dim2": row_dim2,
        "dim3": col_dim1,
        "dim4": col_dim2,
    }


def get_default_pep_data_dir() -> Path:
    """Get default PEP data directory.

    Returns:
        Path to default PEP data directory
    """
    return Path(__file__).parent


__all__ = [
    "load_pep_sam",
    "load_default_pep_sam",
    "load_pep_parameters",
    "get_sam_indices_mapping",
    "get_default_pep_data_dir",
]
