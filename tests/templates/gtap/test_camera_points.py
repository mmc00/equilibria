"""GTAP's own camera points (MAR-218): the squared system and the solve record from
the PATH C API module's NLP-square route, and the settled point from the settle
inside the build, all on the run's camera."""

from __future__ import annotations

from typing import Any

import pytest
from tests.family._prep import _newton_mumps

from equilibria.core import camera

pytest.importorskip("mumps")


class Recorder:
    def __init__(self) -> None:
        self.points: list[tuple[str, str | None]] = []
        self.extra: list[dict[str, Any]] = []

    def shoot(self, point: str, model: Any, period: str | None, **extra: Any) -> None:
        self.points.append((point, period))
        self.extra.append(extra)


@pytest.fixture(scope="module")
def recorded() -> Recorder:
    from tests.templates.gtap.test_gtap7_gempack_parity import _solve_shock

    env = {
        k: v for k, v in _newton_mumps().items() if k != "EQUILIBRIA_ALLOW_LARGE_PYOMO"
    }
    with pytest.MonkeyPatch.context() as mp:
        for k, v in env.items():
            mp.setenv(k, v)
        mp.delenv("EQUILIBRIA_GTAP_MODEL_CACHE", raising=False)
        rec = Recorder()
        with camera.active(rec):
            _, code = _solve_shock("gtap7_3x3", 1, "capFix", solve_nlp=True)
    assert code == 1
    return rec


def test_settle_points_come_first_and_final_once(recorded: Recorder) -> None:
    pts = recorded.points
    starts = [i for i, p in enumerate(pts) if p[0] == "start"]
    # the settle inside the build (base, check), then the main run
    assert [pts[i] for i in starts[:3]] == [
        ("start", "base"), ("start", "check"), ("start", "base"),
    ]  # fmt: skip
    settled = pts.index(("settled", "check"))
    assert pts.count(("settled", "check")) == 1
    assert starts[1] < settled < starts[2]
    assert [p for p in pts if p[0] == "final"] == [("final", None)]
    assert pts[-1] == ("final", None)


def test_every_squared_system_has_its_solve_record(recorded: Recorder) -> None:
    pts = recorded.points
    squared = [i for i, p in enumerate(pts) if p[0] == "squared"]
    assert squared, "no squared point: the NLP-square route did not run"
    for i in squared:
        nxt = next(j for j in range(i + 1, len(pts)) if pts[j][0] == "solve_record")
        assert all(pts[k][0] != "squared" for k in range(i + 1, nxt))
        ex = recorded.extra[i]
        assert len(ex["constraints"]) == len(ex["free_variables"])
        assert {"pyomo", "n_deact", "n_fixed", "forced"} <= set(ex)
    rec = recorded.extra[pts.index(next(p for p in pts if p[0] == "solve_record"))]
    assert {"pyomo", "code", "nit", "residual", "method", "converged", "wall"} <= set(
        rec
    )
