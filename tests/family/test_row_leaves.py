"""The variable leaves of every recorded row, kept as arrays next to the records.

``FamilyBackend.row_leaves()`` is ``fscale.row_leaves`` of each record, computed once
and saved with the records, so a warm run reads it instead of walking the expression
trees (``fscale.leaf_table``, ``squared_system._cross_pattern``, ``shock._leaves``).
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

from tests.family.test_squared_system import _backends  # noqa: E402

DS = "gtap7_3x3"


@pytest.fixture(scope="module")
def backends():
    return _backends(DS)


def _no_walks(monkeypatch):
    from equilibria.family import recorder

    def boom(*a, **k):
        raise AssertionError("an expression tree was walked")

    monkeypatch.setattr(recorder.Node, "var_leaves", boom)


@pytest.mark.parametrize("which", ["backend", "cross"])
def test_row_leaves_are_the_leaves_of_each_record(backends, which):
    from equilibria.family.fscale import row_leaves

    _p, backend, _state, cross = backends
    owner = backend if which == "backend" else cross
    table = owner.row_leaves()
    k = 0
    for fam, recs in owner.records.items():
        assert table.fam_off[fam] == k
        for _idx, res in recs:
            assert table.leaves(k) == row_leaves(res), (fam, k)
            k += 1
    assert table.n_rows == k


@pytest.mark.parametrize("which", ["backend", "cross"])
def test_saved_and_loaded_without_walking_the_trees(backends, tmp_path, which):
    from equilibria.backends.family_backend import FamilyBackend

    _p, backend, _state, cross = backends
    owner = backend if which == "backend" else cross
    want = owner.row_leaves()
    owner.save(tmp_path / "records.pkl")
    loaded = FamilyBackend.load(tmp_path / "records.pkl")
    mp = pytest.MonkeyPatch()
    try:
        _no_walks(mp)
        got = loaded.row_leaves()
    finally:
        mp.undo()
    assert got.vars == want.vars and got.fam_off == want.fam_off
    for a in ("indptr", "code", "flat"):
        assert np.array_equal(getattr(got, a), getattr(want, a)), a


def test_leaf_table_from_the_saved_leaves_gives_the_same_fscale(backends):
    from equilibria.family.fscale import LeafTable, record_fscale, row_name

    _p, backend, state, _cross = backends
    values = {v: np.asarray(state.values[v], dtype=float) for v in backend.var_domains}
    for q in backend.param_domains:  # mutable Parameters are leaves too
        values[q] = np.asarray(state.find_component(q).data, dtype=float)
    rng = np.random.default_rng(0)
    free = {v: rng.random(a.shape) < 0.7 for v, a in values.items()}
    sizes = {v: a.size for v, a in values.items()}
    got = LeafTable(backend.row_leaves(), sizes).fscale(values, free)
    want = record_fscale(backend.records, values, free)
    names = [row_name(f, idx) for f, recs in backend.records.items() for idx, _ in recs]
    assert np.array_equal(got, np.array([want[n] for n in names]))


def test_cross_pattern_from_the_saved_leaves(backends, tmp_path, monkeypatch):
    from equilibria.backends.family_backend import FamilyBackend
    from equilibria.family.squared_system import _cross_pattern

    _p, _backend, _state, cross = backends
    want = _cross_pattern(cross)
    cross.save(tmp_path / "cross.pkl")
    loaded = FamilyBackend.load(tmp_path / "cross.pkl")
    _no_walks(monkeypatch)
    assert _cross_pattern(loaded) == want


def test_shock_reads_the_saved_leaves(backends, tmp_path, monkeypatch):
    from equilibria.backends.family_backend import FamilyBackend
    from equilibria.family.fscale import row_leaves
    from equilibria.family.shock import _leaves

    _p, backend, _state, _cross = backends
    backend.save(tmp_path / "records.pkl")
    loaded = FamilyBackend.load(tmp_path / "records.pkl")
    cases = [
        (fam, tuple(idx), row_leaves(res))
        for fam, recs in backend.records.items()
        for idx, res in recs[:3]
    ]
    _no_walks(monkeypatch)
    for fam, idx, want in cases:
        assert _leaves(loaded, fam, idx) == want, (fam, idx)
    assert _leaves(loaded, "eq_not_recorded", ()) == set()
