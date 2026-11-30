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
