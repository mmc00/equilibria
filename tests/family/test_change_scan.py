"""``gates.change_scan`` on arrays gives what the cell-by-cell scan gave, bit for bit,
and the volume and decomp gates pass it their thresholds as arrays."""

from __future__ import annotations

from typing import Any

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


def _worst_gap_by_cells(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    d = np.vectorize(lambda x, y: rel_diff(x, y, y, gates.ABS_FLOOR))(a, b)
    i = np.unravel_index(int(np.nanargmax(d)), d.shape) if d.size else ()
    return float(d[i]) if d.size else 0.0, i


def _worst_cells_by_cells(ours, gem, names, n=10):
    rows = []
    for name in names:
        a = np.asarray(ours[name].array, dtype=float)
        b = np.asarray(gem[name].array, dtype=float)
        for ix in np.ndindex(a.shape):
            rows.append(
                (rel_diff(a[ix], b[ix], b[ix], gates.ABS_FLOOR), name, ix, a[ix], b[ix])
            )
    rows.sort(key=lambda r: (r[0] != r[0], r[0]), reverse=True)
    return [gates._cell(h, ix, m, g, d) for d, h, ix, m, g in rows[:n]]


@pytest.mark.parametrize("seed", range(4))
def test_worst_gap_and_worst_cells_on_arrays(seed):
    from types import SimpleNamespace

    ours, gem, _, _ = _case(seed)
    ties = ours.copy()
    ties[0, 0, :] = gem[0, 0, :] * 1.5  # equal gaps: the order among them is kept
    tables = {
        "A": (ours, gem),
        "B": (ties, gem),
        "C": (np.array(2.0), np.array(1.0)),
    }
    # duck-typed stand-ins for HeaderArray
    o: Any = {k: SimpleNamespace(array=v[0]) for k, v in tables.items()}
    g: Any = {k: SimpleNamespace(array=v[1]) for k, v in tables.items()}
    for k, (a, b) in tables.items():
        got, want = gates.worst_gap(a, b), _worst_gap_by_cells(a, b)
        assert got[1] == want[1] and (got[0] == want[0] or got[0] != got[0]), k
    for n in (1, 3, 10, 500):
        got = gates.worst_cells(o, g, list(tables), n)
        want = _worst_cells_by_cells(o, g, list(tables), n)
        assert len(got) == len(want)
        for x, y in zip(got, want, strict=True):
            assert x.keys() == y.keys()
            for k in x:
                same_nan = isinstance(x[k], float) and x[k] != x[k] and y[k] != y[k]
                assert same_nan or x[k] == y[k], (k, x, y)
