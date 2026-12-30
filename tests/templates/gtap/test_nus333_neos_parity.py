"""nus333 (Burfisher's 3x3) against the recorded GAMS runs of the same model.

- +10 % on the power of every import tariff (NEOS job 18744693, comp_nus333.gms):
  the % change of GDP, income and utility per region, and every cell of the GAMS GDX
  (``scripts/gtap/diff_gams_full.py``).
- -30 % of the ROW land endowment (NEOS job 18753059, comp_nus333_landshock.gms):
  the % change of the same three.

The savings price is the one place where equilibria follows GTAP v7 and not GAMS
(GAMS uses ``chiSave**2``): u[ROW] of the tariff run and the shock's psave, chiSave
and us are left to GEMPACK (test_nus333_psave_gtap.py).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

from equilibria.sources import reference

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts" / "gtap"))

import diff_gams_full as full  # noqa: E402  # ty: ignore[unresolved-import]

pytestmark = pytest.mark.needs_path

# (base, shock) levels of the GAMS runs.
TARIFF = {
    ("gdpmp", "USA"): (14.0617801139, 14.7063426837),
    ("gdpmp", "ROW"): (41.7695611026, 42.4668724204),
    ("regy", "USA"): (12.8018441072, 13.3823164142),
    ("regy", "ROW"): (37.0999386636, 37.6635926896),
    ("u", "USA"): (1.0, 1.0016493028),
}
LAND = {
    ("gdpmp", "USA"): (14.0617801139, 13.9713240),
    ("gdpmp", "ROW"): (41.7695610, 40.7481620),
    ("regy", "USA"): (12.8018441, 12.7200460),
    ("regy", "ROW"): (37.0999390, 36.1951400),
    ("u", "USA"): (1.0, 1.0013400),
    ("u", "ROW"): (1.0, 0.9891750),
}
# The shock cells where equilibria follows GTAP v7, not GAMS.
GTAP_V7_NOT_GAMS = {"psave": 2, "chiSave": 1, "us": 2}


def _solve(shock: dict[str, Any] | None = None) -> full.Solved:
    case = full.load_case("nus333")
    if shock is not None:
        case = case._replace(shock=shock)
    solved = full.solve_case(case)
    assert solved.codes == {"base": 1, "check": 1, "shock": 1}
    return solved


@pytest.fixture(scope="module")
def tariff_run() -> full.Solved:
    return _solve()


@pytest.fixture(scope="module")
def land_run() -> full.Solved:
    return _solve({"aft": {("ROW", "LAND"): -30.0}})


def _pct_gap(m: Any, var: str, region: str, levels: tuple[float, float]) -> float:
    """The % change of ``var[region]`` minus GAMS's, in percentage points."""
    from pyomo.environ import value

    comp = getattr(m, var)
    py = float(value(comp[region, "shock"])) / float(value(comp[region, "base"]))
    return 100.0 * (py - levels[1] / levels[0])


@pytest.mark.parametrize(("var", "region"), TARIFF)
def test_tariff_pct_changes_match_gams(tariff_run, var, region) -> None:
    gap = _pct_gap(tariff_run.model, var, region, TARIFF[var, region])
    assert abs(gap) <= 0.01, f"{var}[{region}] {gap:+.4f} pp from GAMS"


@pytest.mark.parametrize(("var", "region"), LAND)
def test_land_pct_changes_match_gams(land_run, var, region) -> None:
    gap = _pct_gap(land_run.model, var, region, LAND[var, region])
    assert abs(gap) <= 0.05, f"{var}[{region}] {gap:+.4f} pp from GAMS"


@pytest.mark.needs_gdxdump
def test_every_gams_cell_of_the_tariff_run(tariff_run) -> None:
    gdx = reference("nus333", "gams", **full.REFERENCES["nus333"]) / "out.gdx"
    rows, counts, _ = full.diff_against(tariff_run, gdx, "nus333")
    off = {
        (r["phase"], r["var"]): int(r["diverge"]) + int(r["missing"])
        for r in rows
        if r["var"] != "__SUMMARY__" and (int(r["diverge"]) or int(r["missing"]))
    }
    assert off == {("shock", v): n for v, n in GTAP_V7_NOT_GAMS.items()}
    # 854 and 860 cells: a comparison that lost its variables would pass otherwise
    assert (
        counts["base"]["cells_total"] >= 850 and counts["shock"]["cells_total"] >= 850
    )
