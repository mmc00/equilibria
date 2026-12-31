"""ESUBC different from ESUBT, against GAMS (MAR-411).

With ``sigmand`` taken from ESUBT, 98.5 % of the cells of the shock still matched at the
1 % of the other gates, above their floor. So here every cell has to match, at 1e-3.
At 1e-4 only ``psave`` and ``chiSave`` differ (4 cells), the same ones as in gtap7_3x3.
"""

from __future__ import annotations

import importlib.util

import pytest

from tests.family._parity import family_match, gams_reference
from tests.templates.gtap import test_gtap7_mcp_parity as mcp_gate

pytestmark = [pytest.mark.integration, pytest.mark.needs_gdxdump]

DATASET = "gtap7_3x3_esubc"


@pytest.mark.parametrize(
    "backend",
    ["family", pytest.param("pyomo", marks=pytest.mark.pyomo_solve)],
)
def test_every_cell_matches_gams(backend, monkeypatch):
    monkeypatch.setattr(mcp_gate, "TOL", 1e-3)
    gdx = gams_reference(DATASET, 1, "pure")
    if backend == "family":
        pytest.importorskip("jax")
        per = family_match(DATASET, 1, "pure", gdx)
    else:
        if importlib.util.find_spec("path_capi_python") is None:
            pytest.skip("PATH solver (path_capi_python) not available")
        per = mcp_gate._solve_and_measure(DATASET, 1, "pure", gdx)
    for stage in ("base", "check", "shock"):
        assert per[stage]["code"] == 1, stage
        assert per[stage]["total"] > 1000, stage
        assert per[stage]["match"] == 100.0, (stage, per[stage])
