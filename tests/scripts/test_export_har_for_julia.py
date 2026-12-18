"""The Julia export replaces a tiny ETRQ only where the CET cannot bind (MAR-326).

GTAP 10A writes ETRQ = -1e-6, which overflows Julia's calibration, so the export
passes -5 instead. That leaves the solution unchanged only with a diagonal MAKE
matrix (one activity per commodity); with another one the export must refuse.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "gtap_julia"))
import export_har_for_julia as ex  # noqa: E402  # ty: ignore[import-not-found]


def _make(off_diagonal: float) -> dict:
    makb = np.zeros((2, 2, 1))
    makb[0, 0, 0], makb[1, 1, 0] = 10.0, 20.0
    makb[0, 1, 0] = off_diagonal
    return {"MAKB": SimpleNamespace(array=makb)}


def _prm(etrq: float) -> dict:
    return {"ETRQ": SimpleNamespace(array=np.full((2, 1), etrq))}


def test_a_diagonal_make_lets_the_tiny_etrq_through() -> None:
    ex.check_etrq_override(_make(0.0), _prm(-1e-6))


def test_an_off_diagonal_make_refuses_the_tiny_etrq() -> None:
    with pytest.raises(ValueError, match="MAKB"):
        ex.check_etrq_override(_make(3.0), _prm(-1e-6))


def test_a_real_etrq_needs_no_check() -> None:
    ex.check_etrq_override(_make(3.0), _prm(-5.0))


def test_gtap7_3x3_exports(tmp_path: Path) -> None:
    paths = ex.export("gtap7_3x3", tmp_path)
    rows = [
        r for r in paths["params"].read_text().splitlines() if r.startswith("etrq,")
    ]
    assert rows and all(float(r.rsplit(",", 1)[1]) == -5.0 for r in rows)
