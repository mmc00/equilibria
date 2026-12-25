"""
PEP unified calibration using SAM directly from Excel.

This variant mirrors GAMS-style Excel ingestion and avoids GDX reads for SAM.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from equilibria.templates.data.pep import load_pep_sam
from equilibria.templates.pep_calibration_unified import PEPModelCalibrator


def _build_sam_data_from_excel(filepath: Path | str) -> dict[str, Any]:
    """Convert SAM Excel file into internal dict consumed by calibrators."""
    sam_path = Path(filepath)
    sam4d = load_pep_sam(sam_path, rdim=2, cdim=2, sparse=True, check=False)

    sam_matrix: dict[tuple[str, str, str, str], float] = {}
    records: list[dict[str, Any]] = []

    for keys, value in sam4d.to_gdx_records():
        if len(keys) != 4:
            continue
        key = tuple(str(k).upper() for k in keys)
        val = float(value)
        sam_matrix[key] = val
        records.append({"indices": list(key), "value": val})

    return {
        "filepath": str(sam_path),
        "source": "excel",
        "sam_matrix": sam_matrix,
        "symbols": [{"name": "SAM", "records": records}],
        "elements": [],
    }


class PEPModelCalibratorExcel(PEPModelCalibrator):
    """Unified calibrator that loads SAM from Excel instead of GDX."""

    def _load_sam(self) -> dict[str, Any]:
        return _build_sam_data_from_excel(self.sam_file)
