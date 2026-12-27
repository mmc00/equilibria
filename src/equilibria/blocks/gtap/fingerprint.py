"""The one cache key shared by the model cache and the seed cache.

Both caches used to build their key by hand and drifted apart: the same
"shifts/elasticities missing from the key" fix had to land twice in one day
(b15f9b9 seed, b5b191e model), the seed key kept a 5-field closure allowlist
after the model key had moved to ``model_dump()`` because that allowlist let
``va_subsidy_basis`` collide, and the seed key covered no code at all.

The key covers:

  * every attribute of ``params``: the data CONTENT, not file paths
  * every closure field, via ``model_dump()``
  * the residual region and the caller's flags
  * the source of every ``.py`` under ``CODE_FOLDERS`` (+ ``CODE_FILES``): the
    code that builds the model AND the code that solves it, because the settled
    seed comes out of a full settle solve.  Modules outside these paths that the
    build imports must be added here.
  * the Python version and the versions of ``NUMERIC_DISTS``: the same code on
    another numeric stack settles to a different seed (a 20x41 seed from Pyomo
    6.9.5 / SciPy 1.17.1, reused under 6.10.1 / 1.18.0, killed the shock).

When any of that cannot be read, ``fingerprint`` returns ``None`` and the caller
must skip the cache.  Refusing to cache is safe; a key that does not cover what
it claims to cover is not.
"""

from __future__ import annotations

import ast
import hashlib
import importlib.metadata
import sys
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

_SEP = "\x1f"

# Folders (relative to the equilibria package root) whose Python source can change
# the built model or the settled seed.  Walked recursively, so a new module is
# covered the day it appears -- the old hand list missed floors.py,
# declarations.py, agents.py and the whole driver/solver.
CODE_FOLDERS = (
    "blocks/gtap",
    "templates/gtap",
    "solver",
    "backends",
    "core",
    "contracts",  # gtap_contract builds on it
    "babel/gdx",  # reads the ref GDX that seeds the model
)
CODE_FILES = ("blocks/base.py", "model.py")  # model.py: the block composer

# Distributions whose version can move the built model or the settled seed.
# pymumps is optional: "absent" is keyed like any other version.
NUMERIC_DISTS = ("pyomo", "numpy", "scipy", "pandas", "pymumps")

# Groups of numeric data on GTAPParameters.  Every attribute of every group is
# digested (the old keys hashed 8 hand-picked arrays and missed rtms, rtxs, vom,
# makb...: two runs differing only in tariffs shared a model).  A non-numeric
# value inside these groups means a broken load: refuse to key it.
_NUMERIC_GROUPS = (
    "benchmark",
    "taxes",
    "elasticities",
    "shifts",
    "shares",
    "calibrated",
)

_MAX_DEPTH = 12


class _Uncoverable(Exception):
    """A value the digest cannot cover deterministically."""


def _package_root() -> Path:
    # .../equilibria/blocks/gtap/fingerprint.py -> .../equilibria
    return Path(__file__).resolve().parent.parent.parent


def _repr_key(obj) -> str:
    """repr used for ordering/keys; refuses the default repr, whose memory
    address would change the key from one process to the next."""
    r = repr(obj)
    if " at 0x" in r:
        raise _Uncoverable(r)
    return r


def _feed(h, obj, numeric: bool, depth: int = 0, *, fast: bool = False) -> None:
    """Stream a deterministic encoding of ``obj`` into ``h``.

    Dicts are walked in sorted-key order, objects by their sorted attributes,
    numbers rounded to 10 decimals (so ``1`` and ``1.0`` match, as do a list and
    a tuple with the same items).  A ``Path`` counts by the CONTENT of its file:
    loaders store their source path on params, and the key must not change when
    the same data is loaded from another location.  ``numeric`` is set inside
    ``_NUMERIC_GROUPS``, where only numbers (or None) may sit at the leaves.

    ``fast`` (the cache keys): a dict whose values are all plain ints or floats goes in
    as one array (same rules, another encoding). Off by default: the saved prep
    snapshots (``equilibria.backends.prep_snapshot``) hash params with this encoding.

    Raises ``_Uncoverable`` (= do not cache) for anything it cannot encode
    deterministically: a non-number inside a numeric group, an unreadable path,
    a callable or class, or a default repr carrying a memory address.
    """
    if depth > _MAX_DEPTH:
        raise _Uncoverable("too deep")
    if obj is None or isinstance(obj, bool):
        h.update(repr(obj).encode())
    elif isinstance(obj, Enum):
        h.update(b"e" + type(obj).__name__.encode() + b".")
        _feed(h, obj.value, numeric, depth + 1, fast=fast)
    elif isinstance(obj, (int, float)):
        h.update(b"n" + repr(round(float(obj), 10)).encode())
    elif hasattr(obj, "item") and hasattr(obj, "dtype") and not hasattr(obj, "__len__"):
        _feed(h, obj.item(), numeric, depth + 1, fast=fast)  # numpy scalar
    elif isinstance(obj, str):
        if numeric:
            raise _Uncoverable(f"non-numeric value {obj!r}")
        h.update(b"s" + obj.encode())
    elif fast and isinstance(obj, dict) and _all_numbers(obj.values()):
        # the large params tables: one array, not a step per cell (same rules: int
        # and float alike, rounded to 10 decimals, keys in sorted repr order)
        import numpy as np

        items = sorted((_repr_key(k), v) for k, v in obj.items())
        h.update(b"{#")
        h.update(b"\x00".join(k.encode() for k, _ in items))
        vals = np.fromiter((v for _, v in items), dtype=np.float64, count=len(items))
        rounded = np.round(vals, 10)  # x * 1e10 overflows for |x| near the max
        rounded = np.where(np.isinf(rounded) & np.isfinite(vals), vals, rounded)
        h.update(b"#" + rounded.tobytes() + b"}")
    elif isinstance(obj, dict):
        h.update(b"{")
        for k, v in sorted(obj.items(), key=lambda kv: _repr_key(kv[0])):
            h.update(_repr_key(k).encode() + b":")
            _feed(h, v, numeric, depth + 1, fast=fast)
        h.update(b"}")
    elif isinstance(obj, (list, tuple)):
        h.update(b"[")
        for v in obj:
            _feed(h, v, numeric, depth + 1, fast=fast)
        h.update(b"]")
    elif isinstance(obj, (set, frozenset)):
        h.update(b"<")
        for v in sorted(obj, key=_repr_key):
            _feed(h, v, numeric, depth + 1, fast=fast)
        h.update(b">")
    elif isinstance(obj, Path):
        digest = file_digest(obj)
        if digest is None:
            raise _Uncoverable(f"unreadable path {obj}")
        h.update(b"f" + digest.encode())
    elif hasattr(obj, "index") and hasattr(obj, "to_dict"):
        _feed(h, obj.to_dict(), numeric, depth + 1, fast=fast)  # pandas: keep the index
    elif hasattr(obj, "tolist"):
        _feed(h, obj.tolist(), numeric, depth + 1, fast=fast)  # numpy array
    elif callable(obj) or isinstance(obj, type):
        # vars() of a function is empty, so every callable would hash alike.
        raise _Uncoverable(f"callable {obj!r}")
    elif hasattr(obj, "__dict__"):
        h.update(type(obj).__name__.encode() + b"(")
        for name, val in sorted(vars(obj).items()):
            h.update(name.encode() + b"=")
            _feed(h, val, numeric, depth + 1, fast=fast)
        h.update(b")")
    else:
        h.update(b"r" + _repr_key(obj).encode())


def _all_numbers(values) -> bool:
    """Every value a plain int or float (a bool is not: it encodes as its repr)."""
    return all(type(v) is float or type(v) is int for v in values)


def _has_benchmark(params) -> bool:
    bm = getattr(params, "benchmark", None)
    if bm is None or not hasattr(bm, "__dict__"):
        return False
    return any(isinstance(v, dict) and v for v in vars(bm).values())


def _params_digest(params) -> str | None:
    """Digest EVERY attribute of ``params``: the numeric groups strictly, the rest
    (sets, closure-derived flags written by build_block_model...) generically."""
    if not _has_benchmark(params):
        # No benchmark content: a key here would be stable and cover nothing.
        return None
    h = hashlib.sha256()
    try:
        for name, val in sorted(vars(params).items()):
            h.update(name.encode() + b"=")
            _feed(h, val, numeric=name in _NUMERIC_GROUPS, fast=True)
    except _Uncoverable:
        return None
    return h.hexdigest()[:24]


def file_digest(path) -> str | None:
    """Digest of a file's CONTENT (a ref GDX, say), or None when unreadable."""
    try:
        return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:24]
    except (OSError, TypeError):
        return None


# Closure fields added after the committed photos: left empty they are not fed, so
# every closure that does not use them keeps its print (and the photos stay fresh).
_LATER_EMPTY_FIELDS = ("fixed_real_wage",)


def _closure_digest(closure) -> str | None:
    dump = getattr(closure, "model_dump", None)
    if dump is None:
        return None
    h = hashlib.sha256()
    try:
        fields = dump()
        for name in _LATER_EMPTY_FIELDS:
            if not fields.get(name, True):
                del fields[name]
        _feed(h, fields, numeric=False)
    except Exception:
        return None
    return h.hexdigest()[:24]


def _code_files(root: Path) -> list[Path]:
    files = []
    for rel in CODE_FOLDERS:
        files.extend((root / rel).rglob("*.py"))
    files.extend(root / rel for rel in CODE_FILES)
    return sorted(set(files))


def _runtime_digest() -> str:
    parts = [sys.version]
    for name in NUMERIC_DISTS:
        try:
            parts.append(f"{name}={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            parts.append(f"{name}=absent")
    return hashlib.sha256(_SEP.join(parts).encode()).hexdigest()[:24]


def code_digest(files: Iterable[Path]) -> str:
    """Digest of the relative path and bytes of ``files``, in sorted order."""
    root = _package_root()
    h = hashlib.sha256()
    for f in sorted(set(files)):
        h.update(f.relative_to(root).as_posix().encode())
        try:
            h.update(f.read_bytes())
        except OSError:
            h.update(b"missing")
    return h.hexdigest()[:24]


# calls whose text only tells the user something (``require_blocks`` puts it in its error)
_MESSAGE_CALLS = frozenset(
    ("warn", "warning", "info", "debug", "error", "exception", "critical", "print")
    + ("require_blocks",)
)


def _feed_code(h: Any, node: Any, text: bool = True) -> None:
    """Feed a syntax tree without comments, docstrings and the text of messages (``raise``,
    a warning, a log, a ``print``): ``text=False`` below one of them. Own walk and not
    ``ast.dump``, whose output changes with the Python version."""
    if isinstance(node, list):
        h.update(b"[")
        for x in node:
            _feed_code(h, x, text)
        h.update(b"]")
    elif isinstance(node, ast.AST):
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            return  # a docstring, or a constant that does nothing
        if isinstance(node, ast.Constant):
            v = node.value
            h.update(repr("" if isinstance(v, str) and not text else v).encode())
            return
        if isinstance(node, ast.JoinedStr) and not text:
            # the values it shows, in any order: a translation can move them
            parts = []
            for v in node.values:
                if not isinstance(v, ast.FormattedValue):
                    continue
                part = hashlib.sha256()
                _feed_code(part, v, text)
                parts.append(part.digest())
            h.update(b"".join(sorted(parts)))
            return
        if isinstance(node, ast.Call):
            name = getattr(node.func, "attr", getattr(node.func, "id", None))
            text = text and name not in _MESSAGE_CALLS
        text = text and not isinstance(node, ast.Raise)
        h.update(b"(" + type(node).__name__.encode())
        for name, value in ast.iter_fields(node):
            if value is None or value == [] or name in ("ctx", "kind", "type_comment"):
                continue
            h.update(name.encode() + b"=")
            _feed_code(h, value, text)
        h.update(b")")
    else:
        h.update(repr(node).encode() + b",")


def photo_code_digest(files: Iterable[Path]) -> str:
    """Like :func:`code_digest`, but blind to comments, docstrings and messages: they
    cannot move a number, and a photo takes long to retake."""
    root = _package_root()
    h = hashlib.sha256()
    for f in sorted(set(files)):
        h.update(f.relative_to(root).as_posix().encode())
        _feed_code(h, ast.parse(f.read_text(encoding="utf-8")))
    return h.hexdigest()[:24]


def _code_digest() -> str:
    return code_digest(_code_files(_package_root()))


# --- the model print of the saved Pyomo photos --------------------------------
#
# A photo is Pyomo's solution, made once on the Mac and compared against the family
# (JAX) route in every PR.  Its print splits the code in two: a change in a file only
# the Pyomo route runs makes the photo stale (regenerate it); a change in code both
# routes run does not, because the family run must still match the old photo.  Comments,
# docstrings and messages do not count (``photo_code_digest``).
# Per file, not per folder: templates/gtap and solver hold both kinds.  When unsure,
# a file belongs here: a Pyomo-only change filed as shared would let Pyomo drift from
# the photo with nothing re-checking it against GAMS/GEMPACK.
PYOMO_ONLY_FILES = (
    "backends/pyomo_backend.py",
    "backends/pyomo_equations.py",
    "solver/path_capi.py",
    "solver/pyomo_results.py",
    "solver/jacobians",
    "templates/gtap/gtap_model_multiperiod.py",
    "templates/gtap/gtap_model_equations.py",
    "templates/gtap/gtap_solver.py",
    "templates/gtap/gtap_equilibrium.py",
    "templates/gtap/gtap_parity_pipeline.py",
    "templates/gtap/period_debug.py",
    "templates/gtap/altertax",
)
FAMILY_FOLDER = "family"  # the JAX route itself: shared by definition


def _expand(root: Path, rels: Iterable[str]) -> set[Path]:
    out: set[Path] = set()
    for rel in rels:
        p = root / rel
        out |= set(p.rglob("*.py")) if p.is_dir() else {p}
    return out


def pyomo_only_files() -> list[Path]:
    return sorted(_expand(_package_root(), PYOMO_ONLY_FILES))


def shared_files() -> list[Path]:
    root = _package_root()
    code = set(_code_files(root)) | _expand(root, [FAMILY_FOLDER])
    return sorted(code - set(pyomo_only_files()))


@dataclass(frozen=True)
class ModelPrint:
    """What a photo was made from.  ``env`` is recorded, not compared: the photos
    come from the Mac and are read on Linux CI with other versions."""

    data: str
    closure: str
    pyomo_code: str
    shared_code: str
    env: dict[str, str] = field(default_factory=dict, compare=False)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> ModelPrint:
        return cls(**d)


def _env(linsolve: str) -> dict[str, str]:
    env = {"python": sys.version.split()[0], "linsolve": linsolve}
    for name in (*NUMERIC_DISTS, "jax"):
        try:
            env[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            env[name] = "absent"
    return env


def model_print(
    *, data_files: Iterable[Path], closure, residual_region: str, linsolve: str
) -> ModelPrint | None:
    """The print of a photo, or ``None`` when data or closure cannot be covered.

    ``data_files`` are the dataset's input files (basedata.har, sets.har...): their
    content, not the loaded params, so checking a photo never loads the data."""
    h = hashlib.sha256()
    for f in sorted(Path(f) for f in data_files):
        digest = file_digest(f)
        if digest is None:
            return None
        h.update(f.name.encode() + b"=" + digest.encode())
    pd = h.hexdigest()[:24]
    cd = _closure_digest(closure)
    if cd is None:
        return None
    closure_key = hashlib.sha256(_SEP.join([cd, str(residual_region)]).encode())
    return ModelPrint(
        data=pd,
        closure=closure_key.hexdigest()[:24],
        pyomo_code=photo_code_digest(pyomo_only_files()),
        shared_code=photo_code_digest(shared_files()),
        env=_env(linsolve),
    )


def fingerprint(
    namespace: str, *, params, closure, residual_region: str, **flags
) -> str | None:
    """``"<namespace>-<hash>"`` over data, closure, flags and code, or ``None``
    when any of them cannot be covered (the caller then skips the cache)."""
    pd = _params_digest(params)
    cd = _closure_digest(closure)
    if pd is None or cd is None:
        return None
    fields = [
        namespace,
        str(residual_region),
        repr(sorted((k, repr(v)) for k, v in flags.items())),
        cd,
        pd,
        _code_digest(),
        _runtime_digest(),
    ]
    return f"{namespace}-" + hashlib.sha256(_SEP.join(fields).encode()).hexdigest()[:24]
