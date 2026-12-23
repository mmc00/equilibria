"""The run's level-free scaffolding kept on disk next to the records.

``prepare_run`` builds the conditional masks and the ``CellIndex`` from the params and
the arrays' keys only; a second run with the same cache reads both from the records'
folder and gets objects equal to the ones built in memory, bound to its own arrays.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("jax")

DS = "gtap7_3x3"


def _prepare(tmp_path):
    from equilibria.family.run_setup import prepare_run
    from tests.family.test_sp_arrays import _params
    from tests.family.test_squared_system import _route_closure

    p = _params(DS)
    return prepare_run(
        p, _route_closure(), list(p.sets.r)[-1], cache_root=tmp_path, jax_cache=False
    )


def _same_index(a, b):
    assert a.var_off == b.var_off and a.row_off == b.row_off
    assert a.col_names == b.col_names and a.row_names == b.row_names
    assert np.array_equal(a.col_rank, b.col_rank)
    assert np.array_equal(a.row_rank, b.row_rank)


def test_second_run_reads_masks_and_index_from_disk(tmp_path, monkeypatch):
    from equilibria.family import cell_index, prep_square

    run1, mp1 = _prepare(tmp_path)
    assert run1.cell_index is not None and run1.cell_index.fits(mp1)
    assert list(tmp_path.glob("*/scaffold.pkl"))

    def boom(*a, **k):
        raise AssertionError("scaffolding rebuilt on a cache hit")

    monkeypatch.setattr(prep_square.ConditionalMasks, "from_params", boom)
    monkeypatch.setattr(cell_index.CellIndex, "__init__", boom)
    run2, mp2 = _prepare(tmp_path)

    assert run2.masks.outside.keys() == run1.masks.outside.keys()
    for name, m in run1.masks.outside.items():
        assert np.array_equal(run2.masks.outside[name], m), name
        assert run2.masks.get(mp2, name) is run2.masks.outside[name]
    assert run2.cell_index.fits(mp2)
    _same_index(run2.cell_index, run1.cell_index)
    assert run2.cell_index.cache == {}


def test_a_scaffold_for_other_keys_is_rebuilt(tmp_path):
    import pickle

    run1, _ = _prepare(tmp_path)
    (path,) = tmp_path.glob("*/scaffold.pkl")
    data = pickle.loads(path.read_bytes())
    name = next(iter(data["masks"]))
    data["masks"][name] = data["masks"][name][:-1]  # one cell short
    path.write_bytes(pickle.dumps(data))
    run2, mp2 = _prepare(tmp_path)
    assert np.array_equal(run2.masks.outside[name], run1.masks.outside[name])
    assert run2.cell_index.fits(mp2)


def test_no_cache_folder_builds_in_memory(tmp_path, monkeypatch):
    from equilibria.family import disk_cache

    monkeypatch.setattr(disk_cache, "cache_key", lambda *a, **k: None)
    run, mp = _prepare(tmp_path)
    assert run.records_dir is None
    assert run.cell_index.fits(mp)
    assert not list(tmp_path.glob("*/scaffold.pkl"))


def test_period_tables_are_read_from_disk_on_a_second_run(tmp_path, monkeypatch):
    from equilibria.family import squared_system as sqs

    run1, mp1 = _prepare(tmp_path)
    want = sqs._single_period_tables(
        run1.backend, run1.state, mp1, "check", run1.cell_index
    )
    assert list(tmp_path.glob("*/table-sp-check.pkl"))

    def boom(*a, **k):
        raise AssertionError("period tables rebuilt on a cache hit")

    monkeypatch.setattr(sqs, "_build_sp_tables", boom)
    run2, mp2 = _prepare(tmp_path)
    got = sqs._single_period_tables(
        run2.backend, run2.state, mp2, "check", run2.cell_index
    )
    assert got.cells.keys() == want.cells.keys()
    for v, g in want.cells.items():
        c = got.cells[v]
        if g is None or c is None:
            assert g is None and c is None, v
        else:
            assert np.array_equal(c, g), v
    assert got.rows.keys() == want.rows.keys()
    for f, r in want.rows.items():
        assert np.array_equal(got.rows[f], r), f


def test_period_tables_of_another_backend_stay_in_memory(tmp_path):
    from equilibria.family import squared_system as sqs
    from tests.family.test_squared_system import _backends

    run, mp = _prepare(tmp_path)
    _p, other, state, _cross = _backends(DS)  # same records, not the run's object
    sqs._single_period_tables(other, state, mp, "check", run.cell_index)
    assert not list(tmp_path.glob("*/table-sp-check.pkl"))


def test_incidence_pattern_is_read_from_the_store(tmp_path, monkeypatch):
    from equilibria.family import squared_system as sqs

    run1, _ = _prepare(tmp_path)
    want = sqs.incidence_csr(run1.backend, run1.state, store=run1.records_dir)
    assert (run1.records_dir / "incidence_csr.pkl").exists()

    def boom(*a, **k):
        raise AssertionError("incidence pattern rebuilt from the store")

    monkeypatch.setattr(sqs, "_pattern_csr", boom)
    run2, _ = _prepare(tmp_path)
    got = sqs.incidence_csr(run2.backend, run2.state, store=run2.records_dir)
    assert np.array_equal(got.indptr, want.indptr)
    assert np.array_equal(got.indices, want.indices)
    assert got.row_names == want.row_names and got.col_names == want.col_names
    assert got.family_off == want.family_off and got.family_len == want.family_len


def _replicated(run, mp, period="check"):
    from equilibria.family.gtap_periods import GTAPFamilyPeriodModel

    model = GTAPFamilyPeriodModel(run, mp)
    model.replicate_reference(run.closure, run.params, period, fresh=True)
    return model.mp


def test_reference_positions_are_read_from_disk_on_a_second_run(tmp_path, monkeypatch):
    from equilibria.family import gtap_periods

    run1, mp1 = _prepare(tmp_path)
    got1 = _replicated(run1, mp1)
    assert list(tmp_path.glob("*/table-ref-check.pkl"))

    def boom(*a, **k):
        raise AssertionError("reference positions rebuilt on a cache hit")

    monkeypatch.setattr(gtap_periods, "positions", boom)
    run2, mp2 = _prepare(tmp_path)
    got2 = _replicated(run2, mp2)
    for name, v in got1.vars.items():
        w = got2.vars[name]
        assert np.array_equal(v.fixed, w.fixed), name
        assert np.array_equal(v.value, w.value, equal_nan=True), name
        assert np.array_equal(v.lb, w.lb) and np.array_equal(v.ub, w.ub), name
