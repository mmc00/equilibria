"""Gate for the log-levels template: OUR levels model in log form solves and matches
GAMS on gtap7_3x3 — the same parity as the levels blocks (blocks/gtap), proving the
log re-expression is faithful. Reuses the levels test's seed/solve/measure verbatim,
only swapping the single-period source to the log-wrapped blocks.
"""

import os
from pathlib import Path
from typing import Any, cast

import pytest

from equilibria.sources import dataset_dir, find_reference

ROOT = Path(__file__).resolve().parents[3]
DATASET = "gtap7_3x3"
RESIDUAL_REGION = "ROW"
# the GAMS MCP reference with FBEP split out; Python takes the data's subsidy
# sign to match it (the default "gams" basis keeps the old sign, #191)
_REF = find_reference(DATASET, "gams", form="mcp", mode="gtap", ifsub=0, fbep="header")
GDX = None if _REF is None else _REF / "out.gdx"
FLOOR = 99.0

import sys  # noqa: E402

sys.path.insert(0, str(ROOT / "tests" / "templates" / "gtap"))
sys.path.insert(0, str(ROOT / "scripts" / "gtap"))
sys.path.insert(0, str(ROOT / "scripts"))

from equilibria.templates.gtap.gtap_model_multiperiod import PERIODS  # noqa: E402


def _load_params():
    from equilibria.templates.gtap import GTAPParameters

    p = GTAPParameters()
    d = dataset_dir(DATASET)
    p.load_from_har(
        basedata_path=d / "basedata.har",
        sets_path=d / "sets.har",
        default_path=d / "default.prm",
        baserate_path=d / "baserate.har",
    )
    p.set_va_subsidy_basis("gempack")
    return p


def _closure():
    from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig

    return GTAPClosureConfig(
        name="base",
        closure_type="MCP",
        capital_mobility="sluggish",
        fix_endowments=False,
        fix_taxes=False,
        fix_technology=False,
        if_sub=False,
        numeraire="pnum",
        va_subsidy_basis="gempack",
    )


def _strip(x):
    """Drop the GAMS set-prefix (c_/a_/f_/r_) so GDX 'c_Food' matches model 'Food'."""
    return (
        x[2:]
        if (isinstance(x, str) and len(x) > 2 and x[1] == "_" and x[0] in "acfr")
        else x
    )


def _measure(m, period):
    """Cell-by-cell match% vs the GAMS GDX for one period, with the c_/a_ prefix
    stripped and a 1% band — the SAME criterion the levels-block gate uses (identical
    SKIP/RF exclusions, ``_diff_core.GATE_*``), written locally to avoid import-path
    fragility. RF report vars (pm/pmcif/pfa/imptx/…) are EXCLUDED: GAMS computes them
    post-solve and they are not part of the compared equilibrium."""
    from _diff_core import GATE_ALIAS as ALIAS  # ty: ignore[import-not-found]
    from _diff_core import GATE_RF as RF  # ty: ignore[import-not-found]
    from _diff_core import GATE_SKIP as SKIP  # ty: ignore[import-not-found]
    from _diff_core import (  # ty: ignore[import-not-found]
        gams_levels,
        list_populated_vars,
        split_t,
    )
    from pyomo.environ import value

    tot = match = 0
    for vn in list_populated_vars(str(GDX)):
        if vn.lower() in SKIP or vn.lower() in RF:
            continue
        pv = getattr(m, ALIAS.get(vn, vn), None) or getattr(m, vn.lower(), None)
        if pv is None:
            continue
        try:
            g = gams_levels(str(GDX), vn)
        except Exception:
            continue
        for fk, gval in g.items():
            try:
                body, t = split_t(fk)
            except Exception:
                continue
            if t != period:
                continue
            st = tuple(_strip(x) for x in body)
            try:
                mval = float(value(pv[(*st, period)]))
            except Exception:
                continue
            tot += 1
            if abs(mval - gval) <= 0.01 * max(abs(gval), 1e-6) + 0.01:
                match += 1
    return tot, (100.0 * match / tot if tot else 0.0)


@pytest.mark.slow
@pytest.mark.skipif(GDX is None, reason="gtap7_3x3 GAMS reference missing")
def test_loglevels_3x3_nlp_matches_gams():
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap.recipe import gtap_static
    from equilibria.templates.gtap.template import GTAP

    os.environ["EQUILIBRIA_GTAP_SOLVE_NLP"] = "1"
    try:
        gtap = GTAP(
            _load_params(),
            _closure(),
            residual_region=RESIDUAL_REGION,
            ref_gdx=GDX,
            seed_gdx=GDX,
            builder="loglevels",
        )
        ex = Exercise(gtap, gtap_static())
        res = ex.run()
        assert ex.model is not None
        m = cast(Any, ex.model).pyomo
    finally:
        os.environ.pop("EQUILIBRIA_GTAP_SOLVE_NLP", None)
    # the base is the calibrated point (not solved); check and shock are
    for per in ("check", "shock"):
        assert res[per]["code"] == "optimal", (
            f"log-levels NLP {per} did not converge: {res[per]}"
        )
    for per in PERIODS:
        tot, pct = _measure(m, per)
        assert tot > 0, f"{per}: no comparable cells"
        assert pct >= FLOOR, f"log-levels NLP {per} match {pct:.4f} < {FLOOR}"
