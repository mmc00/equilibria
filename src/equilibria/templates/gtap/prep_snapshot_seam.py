"""GTAP's seam for the prep snapshot (MAR-218): every PATH C API solve of the run
returns success without touching the model.

``path_gtap._load_path_capi`` is the one door to the solver for every GTAP solve,
the settle inside the build included, so patching it reaches them all. The fake
shoots the camera point ``"solve"`` with the closure's name and the staged params,
so a GTAP snapshot names each call after its closure (``solve:base``, ...).
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from typing import Any

from equilibria.core import camera


class _FakePathCapi:
    @staticmethod
    def _run_path_capi_nonlinear_full(m: Any, params: Any, **kw: Any) -> dict:
        camera.shoot(
            "solve",
            None,
            None,
            pyomo=m,
            name=kw["closure_config"].name,
            params=params,
        )
        return {"termination_code": 1, "residual": 0.0}


@contextlib.contextmanager
def gtap_fake_seam() -> Generator[None]:
    """Hold the fake PATH C API for the block."""
    from equilibria.solver import path_gtap

    real = path_gtap._load_path_capi
    setattr(path_gtap, "_load_path_capi", lambda: _FakePathCapi)  # noqa: B010
    try:
        yield
    finally:
        setattr(path_gtap, "_load_path_capi", real)  # noqa: B010
