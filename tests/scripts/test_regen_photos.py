"""regen_photos.py (MAR-218): the photos retaken on the core driver equal the
frozen ones the old driver took, on the data they were taken on."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

from equilibria.family import photos

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "family" / "regen_photos.py"
VARIANTS_3X3 = [v for v in photos.VARIANTS if v[0] == "gtap7_3x3"]


def _script() -> Any:
    spec = importlib.util.spec_from_file_location("regen_photos", SCRIPT)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_child_env_turns_caches_off() -> None:
    env = _script().child_env({"EQUILIBRIA_GTAP_MODEL_CACHE": "x", "HOME": "/h"})
    assert "EQUILIBRIA_GTAP_MODEL_CACHE" not in env
    assert env["EQUILIBRIA_SEED_CACHE_DISABLE"] == "1"
    assert env["EQUILIBRIA_GTAP_TR_LINSOLVE"] == "mumps"
    assert env["EQUILIBRIA_GTAP_SOLVE_NLP"] == "1"
    assert env["HOME"] == "/h"


def test_child_env_keeps_the_large_pyomo_opt_in_to_the_caller() -> None:
    """The perf settings carry the opt-in; only the caller's own value may pass."""
    env = _script().child_env({"HOME": "/h"})
    assert "EQUILIBRIA_ALLOW_LARGE_PYOMO" not in env
    assert "GTAP_GATES_SKIP" not in env
    env = _script().child_env({"EQUILIBRIA_ALLOW_LARGE_PYOMO": "1"})
    assert env["EQUILIBRIA_ALLOW_LARGE_PYOMO"] == "1"


def test_the_largest_photo_is_solved_tighter() -> None:
    """At the default tolerance 20x41 stops one Newton step early, 4e-5 off."""
    names = ("EQUILIBRIA_GTAP_TR_RELTOL", "EQUILIBRIA_GTAP_TR_FTOL")
    env = _script().child_env({}, "gtap7_20x41")
    assert [float(env[n]) for n in names] == [1e-10, 1e-11]
    env = _script().child_env({}, "gtap7_3x3")
    assert [float(env[n]) for n in names] == [1e-6, 1e-7]


def test_child_env_drops_the_settings_the_family_refuses() -> None:
    from equilibria.family.run_setup import _UNSUPPORTED_ENV

    env = _script().child_env(dict.fromkeys(_UNSUPPORTED_ENV, "1"))
    assert not set(_UNSUPPORTED_ENV) & set(env)


def test_compare_names_a_changed_cell(tmp_path: Path) -> None:
    import pickle

    import numpy as np

    from equilibria.family.prep_capture import Photo, VarCells

    def photo(v: float) -> Photo:
        cells = VarCells([("a", "base")], np.array([v]), np.array([False]),
                         np.array([0.0]), np.array([np.inf]))  # fmt: skip
        return Photo("A", 1, "base", {"x": cells}, {})

    old, new = tmp_path / "old", tmp_path / "new"
    for d, v in ((old, 1.0), (new, 1.0 + 1e-6)):
        d.mkdir()
        (d / "001_A_base.pkl").write_bytes(pickle.dumps(photo(v)))
    diffs = _script().compare(new, old)
    assert len(diffs) == 1 and "001_A_base.pkl" in diffs[0] and "x" in diffs[0]
    assert _script().compare(old, old) == []


@pytest.mark.parametrize(
    "variant", VARIANTS_3X3, ids=lambda v: photos.closure_tag(*v[1:4])
)
def test_retakes_the_frozen_3x3_photos(variant: tuple, tmp_path: Path) -> None:
    pytest.importorskip("mumps")
    mod = _script()
    ds, ifsub, savf, mode, keep = variant
    root = tmp_path / "data"
    mod.write_photo(ds, ifsub, savf, mode, keep, root=root)
    new = photos.unpacked(ds, ifsub, savf, mode, root=root, cache_root=tmp_path / "c1")
    old = photos.unpacked(ds, ifsub, savf, mode, cache_root=tmp_path / "c2")
    assert {p.name for p in new.iterdir()} == {p.name for p in old.iterdir()}
    diffs = mod.compare(new, old)
    assert not diffs, "\n".join(diffs[:20])
