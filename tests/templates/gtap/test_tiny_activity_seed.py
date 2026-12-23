"""An activity whose output is tiny keeps its own benchmark level as the seed (MAR-370).

GTAP data keep filler values where a country barely produces something (Uruguay's gas,
26 dollars in GTAP 10A: 2.6e-11 in the model's units). The seeds of xp, nd and va were
floored at 1e-8, so once xScale = 10^-round(log10 xp) = 1e11 multiplied them the
activity started at 1000 instead of 2.7 and the check did not start from a solution
(eq_nd residual 557). GAMS has no floor (cal.gms: xp.l = nd.l + va.l).
"""

from __future__ import annotations

import copy

import pytest
from tests.family.test_sp_arrays import load_params

SHRINK = 1e-9  # the 3x3's smallest activity is ~1e-2: this puts one near 1e-11


@pytest.fixture(scope="module")
def tiny():
    p = copy.deepcopy(load_params("gtap7_3x3"))
    bm = p.benchmark
    r, a = sorted({(r, a) for (r, a, _i) in bm.makb})[0]
    for table in ("vdfp", "vmfp", "vdfb", "vmfb"):
        d = getattr(bm, table)
        for k in [k for k in d if k[0] == r and k[2] == a]:
            d[k] = float(d[k]) * SHRINK
    for table in ("evfb", "evfp", "vfm"):
        d = getattr(bm, table, None) or {}
        for k in [k for k in d if k[0] == r and k[2] == a]:
            d[k] = float(d[k]) * SHRINK
    for k in [k for k in bm.makb if k[0] == r and k[1] == a]:
        bm.makb[k] = float(bm.makb[k]) * SHRINK
    return p, r, a


def test_nd_va_seeds_keep_tiny_levels(tiny):
    from equilibria.blocks.gtap._derived_params import nd_bench_data, va_bench_data

    p, r, a = tiny
    bm = p.benchmark
    nd = sum(float(bm.vdfp.get((r, i, a), 0.0)) + float(bm.vmfp.get((r, i, a), 0.0))
             for i in p.sets.i)  # fmt: skip
    assert 0.0 < nd < 1e-8
    assert nd_bench_data(p, p.sets)[(r, a)] == pytest.approx(nd, rel=1e-12)
    va = va_bench_data(p, p.sets)[(r, a)]
    assert 0.0 < va < 1e-8
