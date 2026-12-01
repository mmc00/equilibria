"""Each model-specific SIMPLE block holds at the calibrated base (design,
"Equation by equation", rows 3 link, 8, 10-17, 19, 20)."""

from __future__ import annotations

import pytest
from tests.templates.horridge_simple._helpers import (
    block_at_base,
    max_residual,
    row_count,
)

from equilibria.templates.horridge_simple.blocks import (
    Absorption,
    ExportDemand,
    FactorMarkets,
    GoodsMarkets,
    NationalAccounts,
    SourcePrices,
)
from equilibria.templates.horridge_simple.calibration import calibrate
from equilibria.templates.horridge_simple.data import load_simple

ROWS = {
    SourcePrices: {"e_pdom": 5, "e_pimp": 5},
    ExportDemand: {"e_xexp": 5},
    GoodsMarkets: {"e_xdem": 10, "e_z": 5},
    FactorMarkets: {"e_xfac_i": 2, "e_pfac": 10, "e_lam": 10},
    Absorption: {"e_wtot": 3, "e_xtot": 3},
    NationalAccounts: {"e_wgdpinc": 1, "e_wgdpexp": 1, "e_delb": 1},
}


@pytest.fixture(scope="module")
def cal():  # noqa: ANN201
    return calibrate(load_simple("horridge_simple"))


@pytest.mark.parametrize("cls", list(ROWS), ids=lambda c: c.__name__)
def test_block_holds_at_base(cls, cal) -> None:  # noqa: ANN001
    pm = block_at_base(cls(values=cal.values, start=cal.base), cal)
    rows = ROWS[cls]
    for name, n in rows.items():
        assert row_count(pm, name) == n, name
    assert max_residual(pm, rows) < 1e-12


def test_uses_are_declared(cal) -> None:  # noqa: ANN001
    """Every variable a block reads is in its ``uses`` or declared by it."""
    for cls in ROWS:
        block = cls(values=cal.values, start=cal.base)
        pm = block_at_base(block, cal)
        assert pm is not None
        assert set(block.uses) <= set(cal.base), cls.__name__
