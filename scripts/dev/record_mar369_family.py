"""Re-record the six ``family_*`` cases of the old-route golden (MAR-369).

A sluggish factor now keeps its CET price row (eq_pfteq) and drops the quantity sum
(eq_xft), so the factor block of every gtap7_3x3 family run changes. This runs each
case of ``tests/family/test_gtap_family_on_core.py`` with that test's own steps (the
direct linear solve, no JAX cache) and writes what it gives into
``tests/golden/pr4_old_route_main.json.gz``, the other cases untouched. As MAR-326 did,
run it twice and keep the golden only if the two writes are byte-identical.

usage: python scripts/dev/record_mar369_family.py [--out FILE]
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

GOLDEN = ROOT / "tests" / "golden" / "pr4_old_route_main.json.gz"


def _mp(mp: Any) -> dict:
    return {
        "vars": {
            name: {
                "keys": [repr(k) for k in v.keys],
                "fixed": [bool(x) for x in v.fixed.tolist()],
                "value": v.value.tolist(),
                "lb": v.lb.tolist(),
                "ub": v.ub.tolist(),
            }
            for name, v in mp.vars.items()
        },
        "rows": {
            name: {"keys": [repr(k) for k in r.keys], "active": [bool(x) for x in r.active]}
            for name, r in mp.rows.items()
        },
    }


def record(case: Any) -> dict:
    from tests.family import test_gtap_family_on_core as t

    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP

    t.load_params(t.DS)
    os.environ.update({**t._newton_mumps(), "EQUILIBRIA_GTAP_TR_LINSOLVE": "direct"})
    gdx = t._gdx(case.if_sub) if case.savf == "capFlex" else None
    cache = Path(tempfile.mkdtemp()) / "records"
    shock = {"imptx": {t._shock_cell(cache): 5.0}} if case.user_shock else None
    template = GTAP(
        t._params(t.DS),
        t._closure(case.if_sub, case.savf),
        residual_region=list(t._params(t.DS).sets.r)[-1],
        base_calibrated=True,
        ref_gdx=gdx,
        backend="family",
        cache_root=cache,
        jax_cache=False,
    )
    ex = Exercise(
        template,
        gtap_static(base_calibrated=True, solve_check=True, trade_balance=case.trade_balance),
        shock=shock,
    )
    codes = ex.run()
    return {
        "base_skipped": True,
        "codes": {p: int(codes[p]["code"] == "optimal") for p in ("check", "shock")},
        "mp": _mp(ex.model.mp),  # ty: ignore[unresolved-attribute]
    }


def main() -> None:
    from tests.family import test_gtap_family_on_core as t

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=GOLDEN)
    a = ap.parse_args()
    with gzip.open(GOLDEN, "rt", encoding="utf-8") as f:
        golden = json.load(f)
    for case in t.CASES:
        golden[f"family_{case.name}"] = record(case)
        print(case.name, golden[f"family_{case.name}"]["codes"], flush=True)
    with gzip.GzipFile(a.out, "wb", mtime=0) as f:
        f.write(json.dumps(golden).encode("utf-8"))  # the format the golden was written in


if __name__ == "__main__":
    main()
