"""Load pymumps before JAX runs anything (Windows only); import this before ``jax``.

Loading the MUMPS DLLs while JAX's threads are at work can deadlock on Windows: with
jax 0.12.2 about half of the runs stopped for good inside ``import mumps``, at 0 % CPU
and with no error. Loaded first, they do not. A pymumps that is missing or broken is
left to ``period_newton.family_linsolve``, which says why and falls back to SuperLU.
"""

from __future__ import annotations

import contextlib
import importlib
import sys


def load(platform: str = sys.platform) -> None:
    if platform == "win32":
        with contextlib.suppress(Exception):
            importlib.import_module("mumps")


load()
