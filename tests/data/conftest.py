"""The private GTAP 11 copy for the tests that compare against it (MAR-359)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "data"))
import gtap11_private  # noqa: E402  # ty: ignore[import-not-found]


@pytest.fixture
def gtap11_root() -> Path:
    """Skips where no copy is expected (CI); fails where one is missing."""
    try:
        return gtap11_private.root()
    except gtap11_private.NotAvailable as e:
        pytest.skip(str(e))
