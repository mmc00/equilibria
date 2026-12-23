"""
equilibria.babel - Universal data I/O for economic modeling.

Supports reading and writing:
- GDX (GAMS Data Exchange)
- HAR (GEMPACK Header Array)
- Excel
- CSV
- GTAP databases
"""

from typing import TYPE_CHECKING, Any

from equilibria.babel.gdx import read_gdx

if TYPE_CHECKING:
    from equilibria.babel.sam import SAM
    from equilibria.babel.sam_loader import SAM4D, SAM4DLoader, load_sam_4d

__all__ = ["read_gdx", "SAM", "SAM4D", "SAM4DLoader", "load_sam_4d"]

# The SAM classes need pandas (and pydantic resolves it when the class is defined):
# imported on first use, so reading a HAR or a GDX does not load pandas.
_LAZY = {
    "SAM": "equilibria.babel.sam",
    "SAM4D": "equilibria.babel.sam_loader",
    "SAM4DLoader": "equilibria.babel.sam_loader",
    "load_sam_4d": "equilibria.babel.sam_loader",
}


def __getattr__(name: str) -> Any:
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    import importlib

    value = getattr(importlib.import_module(module), name)
    globals()[name] = value
    return value
