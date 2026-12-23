"""A sluggish factor keeps its CET aggregate, not the sum of its quantities (MAR-369).

gtap7_10x7 (GTAP 10A), tm +10 % on every route, capFlex: Japan's land price rises by
12-20 % across its three farm activities, so the two rules part. GEMPACK (E_qes2 +
E_pe2) and GAMS (pfeq + the free row pfteq; model.gms:1112 sums quantities only for
omegaf = inf) hold the CET aggregate: pe = 15.6718 %. With eq_xft (the quantity sum)
in place of eq_pfteq, equilibria gave 15.4657 %.
"""

from __future__ import annotations

import pytest

from equilibria.family.altertax.pct import gempack_changes, read_sl4dump
from equilibria.gtap import (
    GTAP,
    ClosureConfig,
    Exercise,
    gtap_static,
    load,
    results,
    shock,
)
from equilibria.sources import dataset_dir

GEMPACK_RUN = "gempack_tm10_s8-16-32_capflex"  # RunGTAP 3.75 on the own VM (vm.txt)
CELLS = [
    ("pe", ("Land", "JPN")),
    ("pes", ("Land", "Rice", "JPN")),
    ("pes", ("Land", "Crops", "JPN")),
    ("pes", ("Land", "Livestock", "JPN")),
    ("qes", ("Land", "Rice", "JPN")),
    ("qes", ("Land", "Crops", "JPN")),
    ("qes", ("Land", "Livestock", "JPN")),
]


@pytest.mark.integration
def test_sluggish_land_matches_gempack() -> None:
    root = dataset_dir("gtap7_10x7")
    ref = gempack_changes(read_sl4dump(root / GEMPACK_RUN / "sl4dump.har"))
    p = load(str(root))
    cfg = ClosureConfig.gtap_default(unit_sigma="gempack")
    tm = {(i, d): 10.0 for i in p.sets.i for d in p.sets.r}
    ex = Exercise(
        GTAP(p, cfg, residual_region=list(p.sets.r)[-1], backend="family"),
        gtap_static("gtap", solve_check=True),
        shock=shock({"tm": tm}, p, cfg),
    )
    ex.run()
    tables = results(ex).tables
    for var, cell in CELLS:
        ours = float(tables[var].loc[cell, "pct"])
        theirs = next(
            v
            for k, v in ref[var].items()
            if tuple(map(str.lower, k)) == tuple(c.lower() for c in cell)
        )
        assert abs(ours - theirs) < 1e-3, (var, cell, ours, theirs)
