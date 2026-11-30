"""``gates.change_scan`` on arrays gives what the cell-by-cell scan gave, bit for bit,
and the volume and decomp gates pass it their thresholds as arrays."""

from __future__ import annotations

import numpy as np
import pytest

from equilibria.compare.measure import rel_diff
from equilibria.family.altertax import gates


def _scan_by_cells(name, ours, gem, thr, level_cols=None):
    """The scan as it was: one Python step per cell (the oracle)."""
    ours = np.asarray(ours, dtype=np.float64)
    gem = np.asarray(gem, dtype=np.float64)
    above, abs_bad = [], []
    for ix in np.ndindex(ours.shape):
        m, g = float(ours[ix]), float(gem[ix])
        t = thr(ix)
        d = rel_diff(m, g, g, gates.ABS_FLOOR)
        if level_cols is not None and level_cols(ix):
            above.append((name, ix, m, g, d, d <= gates.TOL_CHANGE))
        elif max(abs(m), abs(g)) > t:
            above.append((name, ix, m, g, d, m * g > 0 and d <= gates.TOL_CHANGE))
        elif abs(m - g) > t:
            abs_bad.append((name, ix, m, g, t))
    return above, abs_bad


def _same(a, b):
    """Equal lists of tuples, NaN equal to NaN, types included."""
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert len(x) == len(y)
        for u, v in zip(x, y, strict=True):
            assert type(u) is type(v), (x, y)
            if isinstance(u, float) and u != u:
                assert v != v
            else:
                assert u == v, (x, y)


def _case(seed, shape=(5, 4, 3)):
    rng = np.random.default_rng(seed)
    gem = rng.normal(size=shape) * rng.choice([1e-9, 1e-3, 1.0, 50.0], size=shape)
    ours = gem * (1 + rng.normal(scale=1e-5, size=shape))
    flip = rng.random(shape) < 0.05
    ours[flip] = -ours[flip]
    ours[rng.random(shape) < 0.05] = 0.0
    gem[rng.random(shape) < 0.05] = 0.0
    ours.flat[3] = np.nan
    gem.flat[7] = np.nan
    thr = np.abs(rng.normal(scale=1e-3, size=shape))
    lev = np.zeros(shape, dtype=bool)
    lev[..., -1] = True
    return ours, gem, thr, lev


@pytest.mark.parametrize("seed", range(6))
def test_arrays_give_the_cell_by_cell_scan(seed):
    ours, gem, thr, lev = _case(seed)
    want = _scan_by_cells("H", ours, gem, lambda ix: float(thr[ix]), lambda ix: lev[ix])
    got = gates.change_scan("H", ours, gem, thr, level_cols=lev)
    for a, b in zip(got, want, strict=True):
        _same(a, b)


def test_a_scalar_threshold_and_no_level_columns():
    ours, gem, _, _ = _case(9)
    want = _scan_by_cells("H", ours, gem, lambda ix: 1e-4)
    for a, b in zip(gates.change_scan("H", ours, gem, 1e-4), want, strict=True):
        _same(a, b)


def test_callables_still_work():
    ours, gem, thr, lev = _case(3)
    want = _scan_by_cells("H", ours, gem, lambda ix: float(thr[ix]), lambda ix: lev[ix])
    got = gates.change_scan(
        "H", ours, gem, lambda ix: float(thr[ix]), level_cols=lambda ix: lev[ix]
    )
    for a, b in zip(got, want, strict=True):
        _same(a, b)


def test_decomp_thresholds_are_the_region_scale_of_each_cell():
    from types import SimpleNamespace

    regs = ["A", "B", "C"]
    ha = SimpleNamespace(
        set_names=["REG", "COMM", "REG", "COL"],
        set_elements=[regs, ["x", "y"], regs, ["welcnt", "dvol"]],
    )
    scale = np.array([3.0, 0.5, 7.0])
    got = gates.decomp_thresholds(ha, (3, 2, 3, 2), scale)
    for ix in np.ndindex(got.shape):
        assert got[ix] == gates.NOISE * gates.region_scale(ha, ix, scale)
    none = SimpleNamespace(set_names=["COMM"], set_elements=[["x", "y"]])
    assert np.all(gates.decomp_thresholds(none, (2,), scale) == gates.NOISE * 7.0)
