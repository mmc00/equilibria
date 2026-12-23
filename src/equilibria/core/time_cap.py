"""The time cap of a Pyomo run (ADR-0014).

A run on the Pyomo backend may take at most ``PYOMO_MAX_MINUTES``; past that it
stops with :class:`PyomoTimeCapExceeded`, which says to run it on JAX
(``backend="family"``). Pyomo is for debugging on small datasets; a large dataset
is measured on JAX. The family (JAX) backend is never capped.

How the clock is kept: :func:`pyomo_run` opens a clock for the current context
(``Exercise.run`` opens it before the build, so the cap covers the build and
every period; a Pyomo solver called outside an exercise opens its own, so there it
counts one solve). A nested :func:`pyomo_run` reuses the open clock. Inside
:func:`exempt` (the family backend) no clock is opened. :func:`check` raises once
the clock passed its limit, and :func:`remaining` is what a solver passes as its
own time limit (IPOPT ``max_wall_time``, PATH ``time_limit``, the deadline
``newton_tr`` checks each step), so one long solve stops at the cap too.

The cap: ``PYOMO_MAX_MINUTES``; ``EQUILIBRIA_PYOMO_MAX_MINUTES`` may lower it.
``EQUILIBRIA_ALLOW_LARGE_PYOMO=1`` is an approved exception: no cap, or exactly
``EQUILIBRIA_PYOMO_MAX_MINUTES`` when both are set.

Stdlib only, and no ``equilibria`` import: the Claude Code hook
(``scripts/dev/claude_hooks/block_slow_pyomo_run.py``) loads this file by path to
read ``SLOW_PYOMO_DATASETS``.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import time
from collections.abc import Generator, Iterator
from dataclasses import dataclass

# The cap of one Pyomo run, in minutes (decided 2026-12-03, ADR-0014).
PYOMO_MAX_MINUTES = 3.0
# An approved exception: "1" lifts the cap (or sets it to MAX_ENV when given).
ALLOW_ENV = "EQUILIBRIA_ALLOW_LARGE_PYOMO"
# Lowers the cap (minutes); above PYOMO_MAX_MINUTES only with ALLOW_ENV=1.
MAX_ENV = "EQUILIBRIA_PYOMO_MAX_MINUTES"
# Datasets known to take more than the cap on every Pyomo route (GTAP 6 and 7:
# 20x41 ~8-14 min per run). 15x10 is left to the runtime cap: its MCP gate runs
# take 1.1-1.7 min, only its NLP took ~20 min (maintainer, 2026-12-03: the rule
# is by time). Matched as a substring of a dataset name
# (``gtap7_20x41``, ``gtap6_15x10``). The Claude Code hook blocks a Pyomo command
# naming one before it starts.
SLOW_PYOMO_DATASETS: tuple[str, ...] = ("20x41",)


class PyomoTimeCapExceeded(BaseException):
    """A Pyomo run passed its time cap.

    A ``BaseException``, like ``KeyboardInterrupt``: the run must stop, so no
    ``except Exception`` (a solver fallback, a period reported as failed) may
    swallow it and start another long solve. ``finally`` blocks still run."""


def allowed() -> bool:
    """``EQUILIBRIA_ALLOW_LARGE_PYOMO=1``: an approved exception."""
    return os.environ.get(ALLOW_ENV, "").strip() == "1"


def cap_minutes() -> float | None:
    """The cap in minutes, ``None`` when there is none (an approved exception
    without ``EQUILIBRIA_PYOMO_MAX_MINUTES``).

    ``EQUILIBRIA_PYOMO_MAX_MINUTES`` above ``PYOMO_MAX_MINUTES`` without the allow
    key is held at ``PYOMO_MAX_MINUTES``; a value that is not a positive number
    raises ``ValueError``."""
    raw = os.environ.get(MAX_ENV, "").strip()
    if raw:
        try:
            minutes = float(raw)
        except ValueError:
            raise ValueError(f"{MAX_ENV}={raw!r} is not a number of minutes") from None
        if not minutes > 0.0:
            raise ValueError(f"{MAX_ENV}={raw!r} must be a positive number of minutes")
        if allowed():
            return minutes
        return min(minutes, PYOMO_MAX_MINUTES)
    return None if allowed() else PYOMO_MAX_MINUTES


@dataclass(frozen=True)
class _Clock:
    start: float  # time.monotonic() when the run started
    limit: float  # seconds
    what: str


_EXEMPT = object()  # the family backend: no clock
_CLOCK: contextvars.ContextVar[_Clock | object | None] = contextvars.ContextVar(
    "equilibria_pyomo_clock", default=None
)


def message(what: str, elapsed: float, limit: float) -> str:
    """The error of a run that passed its cap."""
    return (
        f"The Pyomo run passed its time cap of {limit / 60.0:g} minutes "
        f"({what}, {elapsed / 60.0:.1f} min). Pyomo is for debugging on small "
        f'datasets: run it on JAX, backend="family" (see the port-to-jax skill, '
        f".agents/skills/port-to-jax/SKILL.md). For an approved exception set "
        f"{ALLOW_ENV}=1 (ADR-0014)."
    )


@contextlib.contextmanager
def pyomo_run(what: str, *, start: float | None = None) -> Generator[None]:
    """Hold a clock over a Pyomo run. Reuses the clock already open (one run
    holds one clock) and opens none inside :func:`exempt` or without a cap.
    ``start`` (a ``time.monotonic()`` value) backdates the clock, e.g. to the
    start of the model build."""
    if _CLOCK.get() is not None:
        yield
        return
    minutes = cap_minutes()
    if minutes is None:
        yield
        return
    t0 = time.monotonic() if start is None else start
    token = _CLOCK.set(_Clock(t0, minutes * 60.0, what))
    try:
        yield
    finally:
        _CLOCK.reset(token)


@contextlib.contextmanager
def exempt() -> Generator[None]:
    """No cap inside (the family backend): a nested :func:`pyomo_run` opens no
    clock."""
    token = _CLOCK.set(_EXEMPT)
    try:
        yield
    finally:
        _CLOCK.reset(token)


def _clock() -> _Clock | None:
    c = _CLOCK.get()
    return c if isinstance(c, _Clock) else None


def remaining() -> float | None:
    """Seconds left on the open clock (may be negative), ``None`` without one."""
    c = _clock()
    if c is None:
        return None
    return c.limit - (time.monotonic() - c.start)


def check(where: str) -> None:
    """Raise :class:`PyomoTimeCapExceeded` once the open clock passed its limit;
    no-op without a clock."""
    c = _clock()
    if c is None:
        return
    elapsed = time.monotonic() - c.start
    if elapsed >= c.limit:
        raise PyomoTimeCapExceeded(message(f"{c.what}, at {where}", elapsed, c.limit))


def stop(where: str) -> None:
    """Raise :class:`PyomoTimeCapExceeded` now: a solver stopped on the time
    limit the clock gave it (its own clock may end a moment before ours)."""
    c = _clock()
    if c is None:
        return
    elapsed = time.monotonic() - c.start
    raise PyomoTimeCapExceeded(message(f"{c.what}, at {where}", elapsed, c.limit))
