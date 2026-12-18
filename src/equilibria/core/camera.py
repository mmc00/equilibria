"""The camera (MAR-218): something a run calls at named points to look at its model.

The driver shoots ``"start"`` (before a period's first step), ``"prepared"``
(after its last step before the solve), ``"solved"`` (after the solve and its
residual) and, once at the end of the outermost run, ``"final"``. Code below the
driver (a solver, a block) may shoot its own points through :func:`current`; a
point it shoots carries its payload as keyword arguments.

The camera is held in a context variable for the length of one run, so a run with
none pays one ``None`` check per point and nothing is switched on by the
environment. A run nested in another (GTAP's settle inside its build) is
photographed by the outer camera.
"""

from __future__ import annotations

import contextlib
from collections.abc import Generator
from contextvars import ContextVar
from typing import Any, Protocol


class Camera(Protocol):
    def shoot(
        self, point: str, model: Any, period: str | None, **extra: Any
    ) -> None: ...


_CAMERA: ContextVar[Camera | None] = ContextVar("equilibria_camera", default=None)
_DEPTH: ContextVar[int] = ContextVar("equilibria_fly_depth", default=0)


def current() -> Camera | None:
    """The camera of the run in progress, or ``None``."""
    return _CAMERA.get()


def depth() -> int:
    """How many driver runs are open (0 outside a run)."""
    return _DEPTH.get()


@contextlib.contextmanager
def active(camera: Camera | None) -> Generator[None]:
    """Hold ``camera`` for the block; ``None`` keeps the camera already held."""
    if camera is None:
        yield
        return
    token = _CAMERA.set(camera)
    try:
        yield
    finally:
        _CAMERA.reset(token)


@contextlib.contextmanager
def flying() -> Generator[int]:
    """One driver run open for the block; yields its depth (1 is the outermost)."""
    token = _DEPTH.set(_DEPTH.get() + 1)
    try:
        yield _DEPTH.get()
    finally:
        _DEPTH.reset(token)


def shoot(point: str, model: Any, period: str | None, **extra: Any) -> None:
    """Call the current camera, if any."""
    cam = _CAMERA.get()
    if cam is not None:
        cam.shoot(point, model, period, **extra)
