"""``savf_flag="capShrFix"``: each region keeps its share of world net investment.

It is GAMS's name for GEMPACK's ``RORDELTA = 0`` (``model.gms:1164-1165``,
``gtapv7.tab`` ``E_qinv``). GEMPACK's records of that closure have only the +10 % tariff
(``test_welfare_decomposition``, ``test_gtap7_gempack_parity``), so the other shocks are
checked here against GAMS, cell by cell: a tariff, labour, a technology and an output
tax. ``psave`` and ``us`` are not in the record: there equilibria follows GTAP v7 and
not GAMS under every closure (``test_nus333_psave_gtap``)."""

from __future__ import annotations

import gzip
import json
from typing import Any

import pytest

from equilibria.gtap import GTAP, Exercise, gtap_static, load, shock
from equilibria.gtap._replicate import SHOCK_STEPS
from equilibria.sources import dataset_dir
from equilibria.templates.gtap.cmf import read_cmf, run_dir

pytestmark = pytest.mark.integration

LEVELS = dataset_dir("nus333_gams_burfisher_levels") / "fixed_shares.json.gz"
REL = 1e-4  # measured on 2026-12-30: 8e-5 at most
ZERO = 1e-8  # GAMS leaves 1e-11 where a flow does not exist


def _solve(exp: str, backend: Any) -> Any:
    folder = str(dataset_dir("nus333"))
    run = read_cmf(run_dir("nus333", exp.lower()), load(folder))
    p = load(folder, prm=run.prm)
    closure = run.closure.model_copy(update={"savf_flag": "capShrFix"})
    ex = Exercise(
        GTAP(p, closure, residual_region="ROW", backend=backend),
        gtap_static("gtap", solve_check=True, shock_steps=SHOCK_STEPS),
        shock=shock(run.shock, p, closure),
    )
    ex.run()
    return ex.model


@pytest.mark.parametrize("backend", ["pyomo", "family"])
@pytest.mark.parametrize("exp", ["TBL46C", "TBL55", "ME7B", "TBL67"])
def test_matches_gams(exp: str, backend: str) -> None:
    if backend == "family":
        pytest.importorskip("jax")
        pytest.importorskip("mumps")
    gams = json.loads(gzip.decompress(LEVELS.read_bytes()))[exp]
    model = _solve(exp, backend)
    share = {tuple(k): x for k, x in gams.pop("chiInv")}
    world = {k[-1]: x for k, x in gams["xigbl"]}
    cells, bad = 0, []
    for var, records in gams.items():
        name = {"regY": "regy", "factY": "facty"}.get(var, var)
        for key, want in records:
            if key[-1] != "shock":
                continue
            idx = tuple(k.removeprefix("a_").removeprefix("c_") for k in key[:-1])
            got = model.value(name, tuple(k for k in idx if k != "hhd"), "shock")
            cells += 1
            if abs(got - want) > max(REL * abs(want), ZERO):
                bad.append((var, idx, got, want))
    assert cells == 151
    assert not bad, f"{len(bad)} of {cells} cells differ, e.g. {bad[:5]}"
    # what the closure is: the residual region, whose row is not written, holds it too
    for r in ("USA", "ROW"):
        # kapEnd = (1 - depr) * kstock + investment
        net = model.value("kapEnd", (r,), "shock") - model.value(
            "kstock", (r,), "shock"
        )
        assert net / world["shock"] == pytest.approx(share[r, "shock"], rel=1e-6)


def test_needs_world_net_investment() -> None:
    from equilibria.blocks.gtap.capflex_risk import investment_shares

    p = load(str(dataset_dir("nus333")))
    shares = investment_shares(p)
    assert sum(shares.values()) == pytest.approx(1.0, abs=1e-12)
    for r in p.sets.r:
        p.benchmark.vdep[r] = p.benchmark.base_investment(r, p.sets.i)
    with pytest.raises(ValueError, match="world net investment"):
        investment_shares(p)
