"""Cache key + store/load for the probe's solve point. Pure (no Pyomo)."""
from __future__ import annotations

import hashlib
import pickle
from pathlib import Path
from typing import Any

_ROOT = Path(__file__).resolve().parents[2]
_SRC = _ROOT / "src" / "equilibria"

# The code whose edits must invalidate a cached point: the blocks, their GTAP
# template and the driver and solvers that run them.
KEY_FILES = sorted(
    path
    for folder in ("blocks/gtap", "templates/gtap", "core", "solver", "family")
    for path in (_SRC / folder).rglob("*.py")
) + [_ROOT / "scripts" / "parity" / "gtap_adapter.py"]

DEFAULT_CACHE_DIR = Path.home() / ".cache" / "equilibria_probe"


def compute_cache_key(dataset: str, scenario: str, backend: str,
                      key_files: list[Path] | None = None) -> str:
    files = KEY_FILES if key_files is None else key_files
    h = hashlib.sha256()
    h.update(dataset.encode())
    h.update(b"\0")
    h.update(scenario.encode())
    h.update(b"\0")
    h.update(backend.encode())
    for p in files:
        h.update(b"\0")
        try:
            h.update(Path(p).read_bytes())
        except OSError:
            h.update(b"<missing>")
    return h.hexdigest()[:16]


def store_solution(key: str, solution: Any, cache_dir: Path | None = None) -> Path:
    d = cache_dir or DEFAULT_CACHE_DIR
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{key}.pkl"
    with path.open("wb") as fh:
        pickle.dump(solution, fh)
    return path


def load_solution(key: str, cache_dir: Path | None = None) -> Any:
    d = cache_dir or DEFAULT_CACHE_DIR
    path = d / f"{key}.pkl"
    if not path.exists():
        return None
    try:
        with path.open("rb") as fh:
            return pickle.load(fh)
    except Exception:
        return None  # corrupt cache → treat as miss


def clear_cache(cache_dir: Path | None = None) -> int:
    d = cache_dir or DEFAULT_CACHE_DIR
    if not d.exists():
        return 0
    n = 0
    for p in d.glob("*.pkl"):
        p.unlink()
        n += 1
    return n
