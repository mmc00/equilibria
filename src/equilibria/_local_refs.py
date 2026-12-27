"""Locate external references (GAMS, GEMPACK, PATH) through the environment.

These paths point to material that is NOT versioned: the reference .gdx/.har files
that GAMS produces, the path-capi-python checkout and the Julia
install. They used to be fixed to the author's disk, so on any other machine the
tests that depend on them failed or were skipped without saying what was missing.

Except for :func:`ref_gdx`, they all return a ``Path`` whether it exists or not
—never ``None``— because callers usually chain ``.exists()`` at module level.
Checking that it exists and deciding whether to skip or fail is up to the caller.

Recognised variables:

``EQUILIBRIA_REFS_DIR``
    Root of the reference .gdx files generated with GAMS (default
    ``~/proyectos2/equilibria_refs``).
``EQUILIBRIA_NUS333_DIR``
    Burfisher's NUS333 package (default ``data/gtap7/nus333`` of the repo).
``EQUILIBRIA_PATH_CAPI_SRC``
    ``src`` directory of the path-capi-python checkout (default
    ``~/proyectos/path-capi-python/src``).
``EQUILIBRIA_PATH_CAPI_LIB_DIR``
    Directory with libpath/liblusol (default, the project's cache).
``EQUILIBRIA_CGE_BABEL_DIR``
    .gms sources of standard GTAP 7 used as reference (default
    ``~/proyectos2/cge_babel``).
``EQUILIBRIA_JULIA_BIN``
    Julia binary (default, the one on PATH or juliaup's).
``EQUILIBRIA_JULIA_PKG``
    Checkout of GlobalTradeAnalysisProjectModelV7.jl (default
    ``~/proyectos/GlobalTradeAnalysisProjectModelV7.jl``).
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path

from equilibria.sources import dataset_dir

__all__ = [
    "cge_babel_dir",
    "julia_bin",
    "julia_pkg_dir",
    "nus333_dir",
    "path_capi_lib_dir",
    "path_capi_src",
    "ref_gdx",
    "refs_dir",
]


def _por_entorno(variable: str, defecto: str) -> Path:
    valor = os.environ.get(variable)
    return Path(valor).expanduser() if valor else Path(defecto).expanduser()


def refs_dir() -> Path:
    """Root of the GAMS reference .gdx files. It may not exist."""
    return _por_entorno("EQUILIBRIA_REFS_DIR", "~/proyectos2/equilibria_refs")


def ref_gdx(*partes: str) -> Path | None:
    """One given .gdx under :func:`refs_dir`, or ``None`` if it is not there."""
    ruta = refs_dir().joinpath(*partes)
    return ruta if ruta.exists() else None


_REPO = Path(__file__).resolve().parents[2]


def nus333_dir() -> Path:
    """Burfisher's NUS333 package: ``data/gtap7/nus333`` of the repo, unless
    ``EQUILIBRIA_NUS333_DIR`` points to another copy. Outside the repo (equilibria
    installed) there is no ``data/``, and without the variable it is an error."""
    valor = os.environ.get("EQUILIBRIA_NUS333_DIR")
    return Path(valor).expanduser() if valor else dataset_dir("nus333")


def path_capi_src() -> Path:
    """``src`` of the path-capi-python checkout. It may not exist.

    It always returns a ``Path`` —never ``None``— because callers usually
    chain ``.exists()`` at module level; returning ``None`` broke test
    collection on a machine without the checkout.
    """
    return _por_entorno("EQUILIBRIA_PATH_CAPI_SRC", "~/proyectos/path-capi-python/src")


def cge_babel_dir() -> Path:
    """Reference .gms sources of standard GTAP 7. They may not exist."""
    return _por_entorno("EQUILIBRIA_CGE_BABEL_DIR", "~/proyectos2/cge_babel")


def julia_bin() -> Path:
    """Julia binary. It may not exist (e.g. in CI).

    Looked up in ``EQUILIBRIA_JULIA_BIN``, then on PATH, and last in the
    user's juliaup install.
    """
    explicito = os.environ.get("EQUILIBRIA_JULIA_BIN")
    if explicito:
        return Path(explicito).expanduser()
    en_path = shutil.which("julia")
    if en_path:
        return Path(en_path)
    return Path("~/.juliaup/bin/julia").expanduser()


def julia_pkg_dir() -> Path:
    """Checkout of GlobalTradeAnalysisProjectModelV7.jl. It may not exist."""
    return _por_entorno(
        "EQUILIBRIA_JULIA_PKG", "~/proyectos/GlobalTradeAnalysisProjectModelV7.jl"
    )


def path_capi_lib_dir() -> Path:
    """Directory with libpath/liblusol.

    The .dylib files are not versioned and live in the main checkout's cache, not
    in each worktree. Looked up, in order: EQUILIBRIA_PATH_CAPI_LIB_DIR, the
    cache of the current directory, and that of the main checkout. Returns the
    first one that contains libpath; if none has it, the current directory's
    cache (so the error message points to where the user would expect to put it).
    """
    candidatos = []
    explicito = os.environ.get("EQUILIBRIA_PATH_CAPI_LIB_DIR")
    if explicito:
        candidatos.append(Path(explicito).expanduser())
    local = Path.cwd() / ".cache" / "path_capi"
    candidatos.extend(
        [local, Path("~/proyectos2/equilibria/.cache/path_capi").expanduser()]
    )
    for cand in candidatos:
        if any((cand / nombre).exists() for nombre in path_capi_lib_names()):
            return cand
    return local


def path_capi_libs() -> tuple[Path, Path | None]:
    """PATH and LUSOL libraries a solve loads: env vars first, else by platform.

    ``PATH_CAPI_LIBPATH`` / ``PATH_CAPI_LIBLUSOL`` win and are returned as given
    (PATHLoader raises on a LUSOL file that does not exist). Without the env
    var, LUSOL is optional for PATH, so a missing file yields ``None``. The
    solve (``solver.path_capi``) and ``equilibria doctor`` both call this.
    """
    import os

    lib = os.environ.get("PATH_CAPI_LIBPATH")
    path_lib = Path(lib).expanduser() if lib else path_capi_lib()
    lusol = os.environ.get("PATH_CAPI_LIBLUSOL")
    if lusol:
        return path_lib, Path(lusol).expanduser()
    found = path_capi_lusol()
    return path_lib, found if found.exists() else None


def path_capi_lib_names() -> tuple[str, ...]:
    """Possible names of the PATH library on this platform.

    The macOS ARM .dylib was the only recognised name until 2026-09-21, so
    on Linux detection gave False even with the library right there:
    upstream publishes `libpath50.so` (ELF x86-64) in path_5.0.05_Linux64.zip,
    not a .dylib. Several are listed because the official binary and the one you
    build yourself do not share a suffix.
    """
    import sys

    if sys.platform == "darwin":
        return ("libpath50.silicon.dylib", "libpath50.dylib")
    if sys.platform.startswith("linux"):
        return ("libpath50.so", "libpath50.silicon.so")
    if sys.platform.startswith("win"):
        return ("path50.dll", "libpath50.dll")
    return ("libpath50.so", "libpath50.dylib")


def path_capi_lusol_names() -> tuple[str, ...]:
    """Possible names of LUSOL, the companion of the PATH library."""
    import sys

    if sys.platform == "darwin":
        return ("liblusol.silicon.dylib", "liblusol.dylib")
    if sys.platform.startswith("linux"):
        return ("liblusol.so", "liblusol.silicon.so")
    if sys.platform.startswith("win"):
        return ("lusol.dll", "liblusol.dll")
    return ("liblusol.so", "liblusol.dylib")


def path_capi_lib() -> Path:
    """Path to this platform's PATH library (whether it exists or not).

    Returns the first name that exists; if none does, the first candidate, so
    that the error message points to what was expected.
    """
    d = path_capi_lib_dir()
    for nombre in path_capi_lib_names():
        if (d / nombre).exists():
            return d / nombre
    return d / path_capi_lib_names()[0]


def path_capi_lusol() -> Path:
    """Path to this platform's LUSOL (whether it exists or not)."""
    d = path_capi_lib_dir()
    for nombre in path_capi_lusol_names():
        if (d / nombre).exists():
            return d / nombre
    return d / path_capi_lusol_names()[0]
