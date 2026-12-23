"""Retake the saved Pyomo photos the family tests compare against (MAR-218).

    <python with pymumps> scripts/family/regen_photos.py --dataset gtap7_3x3 [--dataset ...] | --all

Runs the Pyomo reference of every selected variant (``photos.VARIANTS``) on the
core driver with a ``PhotoCamera``, into
``data/gtap7/<ds>/equilibria_pyomo-photo_<tag>/``, writes its ``model_print.json``
and ``source.yaml`` (ADR-0010), then the Pyomo parity tests of those datasets
against GAMS and GEMPACK (the ``pyomo_solve`` cases, out of PR CI), so a retaken
photo is checked before it is committed.

Each run is a child process with the photos' solver settings (the NLP route,
``NEWTON_MUMPS`` of the perf budget script, MUMPS) and both disk caches off, so
the settle inside the build always runs. MUMPS only: the family runs match a photo
at 1e-9 only with the same linear solver, and the largest dataset needs MUMPS.

``compare(new, old)`` lists the cells where two unpacked photo folders differ
(1e-9 relative); it is how a retaken photo is checked against the one it replaces.
"""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import importlib.util
import json
import math
import os
import pickle
import shutil
import subprocess
import sys
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "scripts" / "dev")]
from write_source import _git_commit, machine_info  # noqa: E402

from equilibria.blocks.gtap.fingerprint import model_print  # noqa: E402
from equilibria.family import photos  # noqa: E402
from equilibria.sources import DATA_ROOT, dataset_dir, sha256_file  # noqa: E402

COMMAND = "scripts/family/regen_photos.py"
GATE_FILES = ("final.pkl", "settled.pkl")
RTOL, ATOL = 1e-9, 1e-12
# The files holding the ``pyomo_solve`` cases: the Pyomo solves that left PR CI
# because the family has a twin, run here against GAMS and GEMPACK instead.
GATE_TESTS = (
    "tests/templates/gtap/test_gtap7_mcp_parity.py",
    "tests/templates/gtap/test_gtap7_nlp_parity.py",
    "tests/templates/gtap/test_gtap7_gempack_parity.py",
    "tests/templates/gtap/test_ifsub_equivalence.py",
)

_CHILD = """
import sys
from pathlib import Path
sys.path[:0] = [{src!r}, {tests!r}, {root!r}]
from equilibria.core import camera
from equilibria.family.photo_camera import PhotoCamera
from templates.gtap.test_gtap7_gempack_parity import _solve_shock
with camera.active(PhotoCamera(Path({out!r}))):
    _, code = _solve_shock({ds!r}, {ifsub}, "{savf}", solve_nlp=True)
print("CODE", code)
"""


def _newton_mumps() -> dict[str, str]:
    (path,) = sorted((ROOT / "scripts" / "gtap").glob("perf_budget_*.py"))
    spec = importlib.util.spec_from_file_location("perf_budget", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return dict(mod.NEWTON_MUMPS)


def child_env(base: Mapping[str, str], dataset: str = "") -> dict[str, str]:
    """The environment of one photo run: ``base`` with the photos' solver settings
    (``photos.TIGHT_NEWTON`` for a ``dataset`` that needs a tighter stop)
    and both disk caches off (a seed-cache hit would skip the settle). The settings
    the family refuses are dropped (a photo on another route is no photo), and the
    large-Pyomo opt-in and the gates skip of the perf settings are not inherited:
    only the caller's own values pass (ADR-0014)."""
    from equilibria.family.run_setup import _UNSUPPORTED_ENV

    newton = _newton_mumps()
    for name in ("EQUILIBRIA_ALLOW_LARGE_PYOMO", "GTAP_GATES_SKIP"):
        newton.pop(name, None)
    env = {
        **base,
        **newton,
        **photos.TIGHT_NEWTON.get(dataset, {}),
        "EQUILIBRIA_GTAP_TR_LINSOLVE": photos.LINSOLVE,
        "EQUILIBRIA_SEED_CACHE_DISABLE": "1",
    }
    for name in ("EQUILIBRIA_GTAP_MODEL_CACHE", *_UNSUPPORTED_ENV):
        env.pop(name, None)
    return env


def _require_mumps() -> None:
    try:
        import mumps  # noqa: F401
    except ImportError:
        sys.exit(
            "regen_photos: pymumps (import mumps) is missing; use the eq-mumps env"
        )


def capture(
    dataset: str, out: Path, *, ifsub: int, savf: str, mode: str, keep: str
) -> int:
    """Run one variant into ``out``; the shock's code (1 when it solved)."""
    if ifsub not in (0, 1) or savf not in ("capFix", "capFlex"):
        raise ValueError(f"unsupported closure ifsub={ifsub} savf={savf}")
    if mode != "gtap":
        raise NotImplementedError(f"mode={mode!r}: only 'gtap' has photos")
    if keep not in ("all", "gate"):
        raise ValueError(f"keep must be 'all' or 'gate', got {keep!r}")
    code = _CHILD.format(
        src=str(ROOT / "src"),
        tests=str(ROOT / "tests"),
        root=str(ROOT),
        out=str(out),
        ds=dataset,
        ifsub=ifsub,
        savf=savf,
    )
    p = subprocess.run(
        [sys.executable, "-c", code],
        env=child_env(os.environ, dataset),
        capture_output=True,
        text=True,
    )
    line = next((s for s in p.stdout.splitlines() if s.startswith("CODE ")), None)
    if line is None:
        raise RuntimeError(p.stderr[-4000:])
    result = int(line.split()[1])
    if result != 1:
        return result
    for f in sorted(out.glob("*_S_*.json")):
        s = json.loads(f.read_text())
        s["closure"] = {
            "ifsub": ifsub,
            "savf": savf,
            "mode": mode,
            "linsolve": photos.LINSOLVE,
        }
        f.write_text(json.dumps(s, indent=1))
    if keep == "gate":
        for f in out.iterdir():
            if f.name not in GATE_FILES and "_S_" not in f.name:
                f.unlink()
    return result


def _residual_region(dataset: str) -> str:
    from equilibria.templates.gtap import GTAPParameters

    d = dataset_dir(dataset)
    p = GTAPParameters()
    p.load_from_har(
        basedata_path=d / "basedata.har",
        sets_path=d / "sets.har",
        default_path=d / "default.prm",
        baserate_path=d / "baserate.har",
    )
    return list(p.sets.r)[-1]  # _solve_shock's default


def pack(folder: Path) -> None:
    """gzip every pickle in ``folder`` (GitHub refuses files over 100 MB) and lower
    every name (the repo's layout rule); ``photos.unpacked`` restores both."""
    for f in sorted(folder.iterdir()):
        name = photos.stored_name(f.name)
        if f.suffix == ".pkl":
            f.with_name(name + ".gz").write_bytes(
                gzip.compress(f.read_bytes(), 6, mtime=0)
            )
            f.unlink()
        elif name != f.name:
            f.rename(f.with_name(name))


def write_photo(
    dataset: str, ifsub: int, savf: str, mode: str, keep: str, *, root: Path = DATA_ROOT
) -> Path:
    """Take one variant and record it; the old photo is replaced only on success."""
    import yaml

    out = photos.photo_dir(dataset, ifsub, savf, mode, root=root)
    tmp = out.with_name(out.name + ".tmp")
    shutil.rmtree(tmp, ignore_errors=True)
    tmp.mkdir(parents=True)
    t0 = time.time()
    started = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    code = capture(dataset, tmp, ifsub=ifsub, savf=savf, mode=mode, keep=keep)
    duration = round(time.time() - t0, 3)
    if code != 1:
        raise RuntimeError(f"{dataset} ifsub={ifsub} {savf}: Pyomo shock code {code}")
    rr = _residual_region(dataset)
    data = dataset_dir(dataset)
    mp = model_print(
        data_files=[data / f for f in photos.DATA_FILES],
        closure=photos.photo_closure(ifsub, savf),  # type: ignore[arg-type]
        residual_region=rr,
        linsolve=photos.LINSOLVE,
    )
    if mp is None:
        raise RuntimeError(f"{dataset}: the model print cannot cover data or closure")
    (tmp / "model_print.json").write_text(json.dumps(mp.to_dict(), indent=1) + "\n")
    pack(tmp)
    record = {
        "kind": "result",
        "model": "gtap7",
        "dataset": dataset,
        "tool": "equilibria-pyomo",
        "variant": {
            "mode": mode,
            "ifsub": ifsub,
            "savf": savf,
            "keep": keep,
            "residual_region": rr,
        },
        "phases": ["base", "check", "shock"],
        "generated_from": {
            "data": {
                "path": data.relative_to(DATA_ROOT).as_posix(),
                "sha256": {f: sha256_file(data / f) for f in photos.DATA_FILES},
            }
        },
        "solver": {"name": "newton_tr", "linsolve": photos.LINSOLVE},
        "command": f"{COMMAND} --dataset {dataset}",
        "equilibria_commit": _git_commit(),
        "exit": {"code": 0},
        "outputs": {
            p.name: sha256_file(p) for p in sorted(tmp.iterdir()) if p.is_file()
        },
        "run": {"date": started, "duration_s": duration, "machine": machine_info()},
        "status": "verified",
        "notes": "",
    }
    (tmp / "source.yaml").write_text(yaml.safe_dump(record, sort_keys=False))
    shutil.rmtree(out, ignore_errors=True)
    tmp.rename(out)
    return out


def _close(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a, b = np.asarray(a, float), np.asarray(b, float)
    same = (a == b) | (np.isnan(a) & np.isnan(b))
    return same | np.isclose(a, b, rtol=RTOL, atol=ATOL)


def _compare_photo(name: str, new: Any, old: Any) -> list[str]:
    out = []
    for f in ("tag", "n", "period", "con_names", "var_names", "incidence",
              "n_deact", "n_fixed", "forced"):  # fmt: skip
        if getattr(new, f) != getattr(old, f):
            out.append(f"{name}: {f} differs")
    for var in sorted(set(new.vars) | set(old.vars)):
        a, b = new.vars.get(var), old.vars.get(var)
        if a is None or b is None:
            out.append(f"{name}: {var} only in {'old' if a is None else 'new'}")
            continue
        if a.keys != b.keys:
            out.append(f"{name}: {var} cells differ")
            continue
        if not np.array_equal(a.fixed, b.fixed):
            out.append(f"{name}: {var} fixed flags differ")
        for f in ("value", "lb", "ub"):
            bad = ~_close(getattr(a, f), getattr(b, f))
            if bad.any():
                i = int(np.argmax(bad))
                out.append(
                    f"{name}: {var}{a.keys[i]} {f} {getattr(a, f)[i]!r} != "
                    f"{getattr(b, f)[i]!r} ({int(bad.sum())} cells)"
                )
    for row in sorted(set(new.rows) | set(old.rows)):
        a, b = new.rows.get(row), old.rows.get(row)
        if a is None or b is None or a.keys != b.keys:
            out.append(f"{name}: row {row} cells differ")
        elif not np.array_equal(a.active, b.active):
            out.append(f"{name}: row {row} active flags differ")
    return out


def _compare_settled(name: str, new: dict, old: dict) -> list[str]:
    out = []
    for var in sorted(set(new) | set(old)):
        a, b = new.get(var, {}), old.get(var, {})
        if set(a) != set(b):
            out.append(f"{name}: {var} cells differ")
            continue
        for k in a:
            if not math.isclose(a[k], b[k], rel_tol=RTOL, abs_tol=ATOL):
                out.append(f"{name}: {var}{k} {a[k]!r} != {b[k]!r}")
                break
    return out


def compare(new: Path, old: Path) -> list[str]:
    """Where the unpacked photo folder ``new`` differs from ``old``: every Var cell
    (value, lb, ub at 1e-9 relative; fixed), every row flag, B's pairing and
    counts, the settled point, and each solve's code. ``model_print.json`` is not
    compared (it fingerprints the code, which moves)."""
    out: list[str] = []
    for f in sorted(Path(old).iterdir()):
        g = Path(new) / f.name
        if not g.exists():
            out.append(f"{f.name}: missing in new")
            continue
        if f.suffix == ".pkl":
            a, b = pickle.loads(g.read_bytes()), pickle.loads(f.read_bytes())
            if isinstance(b, dict):
                out += _compare_settled(f.name, a, b)
            else:
                out += _compare_photo(f.name, a, b)
        elif "_S_" in f.name:
            a, b = json.loads(g.read_text()), json.loads(f.read_text())
            for k in ("n", "period", "code", "converged"):
                if a.get(k) != b.get(k):
                    out.append(f"{f.name}: {k} {a.get(k)!r} != {b.get(k)!r}")
    return out


def gate_command(datasets: list[str]) -> list[str]:
    """The pytest command of the ``pyomo_solve`` cases of ``datasets``. Without
    gdxdump on PATH every GAMS case would skip and the gates would pass: refuse."""
    if shutil.which("gdxdump") is None:
        sys.exit(
            "regen_photos: gdxdump is not on PATH, the GAMS gates would all skip; "
            "put it there (GAMS, or the gamspy_base wheel) or pass --no-gates"
        )
    return [
        sys.executable, "-m", "pytest", "-q", "-m", "pyomo_solve", *GATE_TESTS,
        "-k", " or ".join(datasets),
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--root", type=Path, default=DATA_ROOT)
    ap.add_argument("--no-gates", action="store_true")
    a = ap.parse_args(argv)
    _require_mumps()
    chosen = [v for v in photos.VARIANTS if a.all or v[0] in a.dataset]
    if not chosen:
        sys.exit("regen_photos: no variant selected (--dataset DS or --all)")
    for ds, ifsub, savf, mode, keep in chosen:
        t = time.time()
        out = write_photo(ds, ifsub, savf, mode, keep, root=a.root)
        mb = sum(p.stat().st_size for p in out.iterdir()) / 2**20
        print(
            f"{ds} ifsub={ifsub} {savf}: {(time.time() - t) / 60:.2f} min, "
            f"{mb:.1f} MB -> {out}"
        )
    if a.no_gates:
        return 0
    gate = gate_command(sorted({v[0] for v in chosen}))
    print("gates:", " ".join(gate), flush=True)
    return subprocess.run(gate, cwd=ROOT).returncode


if __name__ == "__main__":
    sys.exit(main())
