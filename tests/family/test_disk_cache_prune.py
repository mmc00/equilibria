"""Records folders nobody used for a week go when a new one is made.

Every change of code or data makes a new ``family-records-<hash>`` folder and the old
ones are never read again: on one machine they reached 16 GB in two weeks.
"""

import os
import time

import pytest

pytest.importorskip("jax")

from equilibria.family import disk_cache  # noqa: E402

_DAY = 86400
KEEP = disk_cache.UNUSED_DAYS


def _name(i: int) -> str:
    return f"family-records-{i:024x}"


def _folder(root, name, age_days):
    d = root / name
    d.mkdir()
    (d / "records.pkl").write_bytes(b"x")
    t = time.time() - age_days * _DAY
    os.utime(d, (t, t))
    return d


def test_a_new_key_removes_only_the_records_unused_past_the_age(tmp_path):
    old = _folder(tmp_path, _name(1), KEEP + 1)
    recent = _folder(tmp_path, _name(2), KEEP - 1)
    others = [
        _folder(tmp_path, n, 400)
        for n in ("photos", "jax", "jax_aot", "family-records-mine", "notes")
    ]
    loose = tmp_path / _name(3)
    loose.write_bytes(b"a file, not a folder")
    os.utime(loose, (0, 0))

    disk_cache.open_records(tmp_path, _name(9))

    assert not old.exists()
    assert recent.exists() and loose.exists()
    assert all(d.exists() for d in others), "only records folders are pruned"
    assert (tmp_path / _name(9)).is_dir()
    assert not list(tmp_path.glob(".pruned-*"))


def test_a_use_counts_as_recent_and_removes_nothing(tmp_path):
    used = _folder(tmp_path, _name(1), KEEP + 1)
    old = _folder(tmp_path, _name(2), KEEP + 1)

    disk_cache.open_records(tmp_path, used.name)  # a hit: stamps, does not prune
    assert old.exists()
    assert time.time() - used.stat().st_mtime < 60

    disk_cache.open_records(tmp_path, _name(9))
    assert used.exists() and not old.exists()


def test_a_link_is_left_alone(tmp_path):
    target = _folder(tmp_path, "elsewhere", 400)
    root = tmp_path / "cache"
    root.mkdir()
    link = root / _name(1)
    try:
        link.symlink_to(target, target_is_directory=True)
    except OSError:
        pytest.skip("no permission to make links here")
    disk_cache.open_records(root, _name(9))
    assert link.exists() and (target / "records.pkl").exists()


def test_a_folder_that_cannot_go_does_not_stop_the_run(tmp_path, monkeypatch):
    old = _folder(tmp_path, _name(1), KEEP + 1)

    def busy(*a, **k):
        raise PermissionError("in use")  # Windows, a file of the folder is open

    monkeypatch.setattr(disk_cache.os, "rename", busy)
    disk_cache.open_records(tmp_path, _name(9))
    assert (old / "records.pkl").exists(), "whole or gone, never half removed"


def test_an_interrupted_removal_is_finished_by_the_next_one(tmp_path):
    left = _folder(tmp_path, f".pruned-{_name(1)}", 0)
    disk_cache.open_records(tmp_path, _name(9))
    assert not left.exists()


def test_no_key_touches_nothing(tmp_path):
    old = _folder(tmp_path, _name(1), 400)
    disk_cache.open_records(tmp_path, None)
    assert old.exists() and len(list(tmp_path.iterdir())) == 1


def test_a_run_prunes(tmp_path):
    from equilibria.family.run_setup import prepare_run
    from tests.family._data import load_params
    from tests.family._oracle import comp_stat_closure

    old = _folder(tmp_path, _name(1), KEEP + 1)
    p = load_params("gtap7_3x3")
    run, _ = prepare_run(
        p, comp_stat_closure(True), "ROW", cache_root=tmp_path, jax_cache=False
    )
    assert not old.exists()
    assert run.records_dir is not None and (run.records_dir / "records.pkl").exists()
