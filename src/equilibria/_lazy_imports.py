"""Submodules a dependency imports eagerly and equilibria never uses, left deferred.

Pyomo's ``pyomo.common.dependencies._finalize_scipy`` imports ``scipy.stats``,
``scipy.integrate`` and ``scipy.spatial`` as soon as scipy is around: ~0.3 s on a Mac,
~2 s on a Windows laptop, on every run. Here they are registered before Pyomo loads as
modules whose code runs on the first read of an attribute they do not have yet (``norm``,
``quad``...), so a user of scipy.stats sees no difference.

``pandas`` too: equilibria imports it at the top of modules every run loads
(``core.calibration_data``), but a family run never uses it (~0.2 s on a Mac, ~1.9 s on
the Windows laptop). ``equilibria.babel`` exports its SAM classes on first use for the
same reason (pydantic reads ``pd.DataFrame`` when the class is defined).

Not ``importlib.util.LazyLoader``: its module loads on ANY attribute read, and a second
``import scipy.stats`` (Pyomo's) reads ``__spec__``, which loaded it at once.
"""

from __future__ import annotations

import importlib.abc
import importlib.util
import sys
import types
from typing import Any

DEFERRED = ("scipy.stats", "scipy.integrate", "scipy.spatial", "pandas")


class _Deferred(types.ModuleType):
    """A module whose import attributes (``__spec__``, ``__path__``...) are set and
    whose code has not run; the first missing attribute runs it."""

    def __getattr__(self, name: str) -> Any:
        _load(self)
        return getattr(self, name)


def _load(module: types.ModuleType) -> None:
    """Run the code of a deferred module (once)."""
    if type(module) is not _Deferred:
        return
    spec = module.__spec__
    if spec is None or spec.loader is None:  # registered with a spec and a loader
        raise ImportError(f"deferred module {module.__name__!r} has no loader")
    module.__class__ = types.ModuleType  # from here on, a plain module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(spec.name, None)  # a later import retries from scratch
        raise


class _ParentFirst(importlib.abc.MetaPathFinder):
    """A meta path finder that runs a deferred package before a submodule of it is
    imported (the order a plain import has: the package's ``__init__`` first). It finds
    nothing itself."""

    def find_spec(self, fullname, path, target=None):  # noqa: ARG002 - the protocol
        parent = sys.modules.get(fullname.rpartition(".")[0])
        if type(parent) is _Deferred:
            _load(parent)
        return None


_PARENT_FIRST = _ParentFirst()


def defer(names: tuple[str, ...] = DEFERRED) -> None:
    """Register ``names`` as deferred modules; a name already imported, or not found,
    is left alone."""
    if _PARENT_FIRST not in sys.meta_path:
        sys.meta_path.insert(0, _PARENT_FIRST)
    for name in names:
        if name in sys.modules:
            continue
        try:
            spec = importlib.util.find_spec(name)
        except (ImportError, ValueError):
            continue
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        module.__class__ = _Deferred
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)
