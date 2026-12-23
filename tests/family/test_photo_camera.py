"""PhotoCamera (MAR-218): a run on the core writes the photo layout the family
tests read (prep_capture's records, the old file names)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from equilibria.core import camera
from equilibria.family import prep_capture
from equilibria.family.photo_camera import PhotoCamera
from tests.family._prep import _newton_mumps

pytest.importorskip("mumps")


@pytest.fixture(scope="module")
def shot(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.templates.gtap.test_gtap7_gempack_parity import _solve_shock

    out = tmp_path_factory.mktemp("photo")
    env = {
        k: v for k, v in _newton_mumps().items() if k != "EQUILIBRIA_ALLOW_LARGE_PYOMO"
    }
    with pytest.MonkeyPatch.context() as mp:
        for k, v in env.items():
            mp.setenv(k, v)
        mp.delenv("EQUILIBRIA_GTAP_MODEL_CACHE", raising=False)
        with camera.active(PhotoCamera(out)):
            _, code = _solve_shock("gtap7_3x3", 1, "capFix", solve_nlp=True)
    assert code == 1
    return out


def test_writes_the_old_layout(shot: Path) -> None:
    names = {p.name for p in shot.iterdir()}
    want = {
        "001_A_base.pkl", "001_A2_base.pkl",
        "002_A_check.pkl", "002_A2_check.pkl", "002_B_check.pkl",
        "002_P_check.pkl", "002_S_check.json",
        "final.pkl", "settled.pkl",
    }  # fmt: skip
    assert want <= names
    pairs = prep_capture.pairs(shot)
    assert len(pairs) == len([n for n in names if "_B_" in n])
    for a, b in pairs:
        assert (a.tag, b.tag) == ("A", "B")
        assert a.n == b.n and a.period == b.period
        assert len(b.con_names) == len(b.var_names) == len(b.incidence)
    s = json.loads((shot / "002_S_check.json").read_text())
    assert s["n"] == 2 and s["period"] == "check" and s["code"] == 1
    final = prep_capture.load(shot / "final.pkl")
    assert final.tag == "final" and final.period == "all" and final.vars


def test_no_p_without_solve_record(shot: Path) -> None:
    # base is never solved (base_calibrated): A and A2 only
    for p in shot.glob("*_base.*"):
        assert p.name.split("_")[1] in ("A", "A2"), p.name


def test_rejects_a_model_with_no_pyomo(tmp_path: Path) -> None:
    with pytest.raises(TypeError, match="Pyomo"):
        PhotoCamera(tmp_path).shoot("start", object(), "base")
