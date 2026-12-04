"""AlterTax on the 20x41: equilibria against GEMPACK's ``gtapv7.exe``, interleaved.

The verdict of the warm-run plan (``specs/templates/gtap/changes/altertax-warm-run``,
item 5): both tools on the same machine, alternating, at least three rounds.

- GEMPACK: ``gtapv7.exe -cmf`` on the recorded inputs of the reference
  (``data/gtap7/<ds>/gempack_altertax-rungtap_tms-rate10_s8-16-32``: its ``run.cmf``,
  ``parameters.prm`` and ``tms_rate10.shk``, plus the dataset's ``sets.har`` and
  ``basedata.har``). Only the solve is timed (no ``altparv7``, no ``sltoht``).
- equilibria: ``altertax_rungtap_measure.py`` as a subprocess (MUMPS, the family disk
  cache in ``--cache``), so the clock includes Python's start-up and ``compare_all``.
  A first run fills the cache and is not counted: the race is the warm run.

Each round runs both tools, the order swapped every round (G E, E G, G E, ...) so a
machine that heats up or slows down does not favour one side. The wall clock of each
subprocess is the measure. ``results.json`` in ``--out`` keeps every run.

From the repo root, in PowerShell::

    uv run python scripts/family/altertax_vs_gempack.py --rounds 3

``--only equilibria`` (or ``gempack``) is a diagnostic, not a race: that tool alone,
back to back, to tell the machine's state between runs (heat) from the tool.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REF = "gempack_altertax-rungtap_tms-rate10_s8-16-32"
MEASURE = ROOT / "scripts" / "family" / "altertax_rungtap_measure.py"
CMF = "altertax.cmf"


def gempack_inputs(dataset: str, run_dir: Path, gtapv7: Path) -> None:
    """The reference's inputs in ``run_dir``; the .cmf's auxiliary files point next to
    ``gtapv7`` (the reference's machine had them in ``C:\\runGTAP375``)."""
    ds = ROOT / "data" / "gtap7" / dataset
    ref = ds / REF
    for f in ("sets.har", "basedata.har"):
        shutil.copy2(ds / f, run_dir / f)
    for f in ("parameters.prm", "tms_rate10.shk"):
        shutil.copy2(ref / f, run_dir / f)
    cmf = (ref / "run.cmf").read_text(encoding="ascii")
    aux = f"Auxiliary files = {gtapv7.with_suffix('')} ;"
    cmf, n = re.subn(r"(?im)^\s*auxiliary files\s*=.*$", lambda _m: aux, cmf)
    if n != 1:
        raise SystemExit(f"{ref / 'run.cmf'}: expected one 'Auxiliary files' line")
    (run_dir / CMF).write_text(cmf, encoding="ascii")


def run_gempack(dataset: str, gtapv7: Path, work: Path) -> dict:
    with tempfile.TemporaryDirectory(prefix="altax_gp_", dir=work) as tmp:
        run_dir = Path(tmp)
        gempack_inputs(dataset, run_dir, gtapv7)
        console = run_dir / "console.txt"
        with console.open("w", encoding="utf-8", errors="replace") as fh:
            t0 = time.perf_counter()
            subprocess.run(
                [str(gtapv7), "-cmf", CMF],
                cwd=run_dir,
                stdout=fh,
                stderr=subprocess.STDOUT,
                check=False,
            )
            wall = time.perf_counter() - t0
        text = console.read_text(encoding="utf-8", errors="replace")
    ok = "completed without error" in text.lower()
    res = next(
        (
            ln.strip()
            for ln in text.splitlines()
            if "maximum residual ratio" in ln.lower()
        ),
        "",
    )
    out = {"tool": "gempack", "wall": wall, "ok": ok, "residual_line": res}
    if not ok:
        out["console_tail"] = text.splitlines()[-30:]
    return out


def run_equilibria(
    dataset: str, cache: Path, work: Path, threads: int | None = None
) -> dict:
    env = {
        **os.environ,
        # SuperLU (the measure script's default) runs out of memory on the 20x41
        "EQUILIBRIA_GTAP_TR_LINSOLVE": "mumps",
        "EQUILIBRIA_FAMILY_CACHE": str(cache),
    }
    if (
        threads is not None
    ):  # MUMPS's OpenMP and the BLAS under it; GEMPACK keeps its own
        for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
            env[var] = str(threads)
    with tempfile.TemporaryDirectory(prefix="altax_eq_", dir=work) as tmp:
        t0 = time.perf_counter()
        p = subprocess.run(
            [sys.executable, str(MEASURE), dataset, "--out", tmp],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        wall = time.perf_counter() - t0
    text = p.stdout + p.stderr
    sec = re.search(r"^seconds exercise ([\d.]+) compare_all ([\d.]+)", text, re.M)
    phases = {
        m.group(1): float(m.group(2))
        for m in re.finditer(r"^phase (\S+) (-?[\d.]+)$", text, re.M)
    }
    ok = p.returncode == 0 and re.search(r"^overall PASS", text, re.M) is not None
    out = {
        "tool": "equilibria",
        "wall": wall,
        "ok": ok,
        "exercise": float(sec.group(1)) if sec else None,
        "compare_all": float(sec.group(2)) if sec else None,
        "phases": phases,  # the exercise's 15 largest phases (seconds)
    }
    if not ok:
        out["output_tail"] = text.splitlines()[-30:]
    return out


def _git_commit() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def _summary(runs: list[dict], tool: str) -> dict:
    w = [r["wall"] for r in runs if r["tool"] == tool and r["ok"]]
    if not w:
        return {"n": 0}
    return {
        "n": len(w),
        "mean": statistics.mean(w),
        "median": statistics.median(w),
        "min": min(w),
        "max": max(w),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dataset", default="gtap7_20x41")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument(
        "--eq-threads",
        type=int,
        default=None,
        help="threads of equilibria's MUMPS/BLAS only (default: the environment's)",
    )
    ap.add_argument(
        "--only",
        choices=("equilibria", "gempack"),
        default=None,
        help="diagnostic: run one tool alone, back to back (not a race)",
    )
    ap.add_argument("--gtapv7", type=Path, default=Path(r"C:\runGTAP375\gtapv7.exe"))
    ap.add_argument(
        "--out",
        type=Path,
        default=Path.home() / ".cache" / "equilibria" / "altertax_vs_gempack",
        help="timings, work folders and (by default) the family cache",
    )
    ap.add_argument(
        "--cache",
        type=Path,
        default=None,
        help="family disk cache (default: <out>/cache, kept between invocations)",
    )
    a = ap.parse_args(argv)
    if not a.gtapv7.exists() and a.only != "equilibria":
        print(f"gtapv7 not found: {a.gtapv7} (pass --gtapv7)", file=sys.stderr)
        return 2
    out: Path = a.out.resolve()
    work = out / "work"
    work.mkdir(parents=True, exist_ok=True)
    cache = (a.cache or out / "cache").resolve()

    meta = {
        "dataset": a.dataset,
        "commit": _git_commit(),
        "machine": {
            "os": platform.platform(),
            "cpu": platform.processor(),
            "cores": os.cpu_count(),
        },
        "omp_num_threads": os.environ.get("OMP_NUM_THREADS"),
        "eq_threads": a.eq_threads,
        "gtapv7": str(a.gtapv7),
        "python": sys.version.split()[0],
    }
    runs: list[dict] = []

    def record(r: dict, label: str) -> None:
        r["label"] = label
        runs.append(r)
        extra = ""
        if r["tool"] == "equilibria" and r.get("exercise") is not None:
            extra = (
                f" (exercise {r['exercise']:.1f}, compare_all {r['compare_all']:.1f})"
            )
        print(f"{label:<22} {r['tool']:<10} {r['wall']:7.1f} s  "
              f"{'ok' if r['ok'] else 'FAILED'}{extra}", flush=True)  # fmt: skip
        if not r["ok"]:
            print("\n".join(r.get("console_tail") or r.get("output_tail") or []))
        payload = {"meta": meta, "runs": runs}
        (out / "results.json").write_text(json.dumps(payload, indent=1))

    print(f"warm-up (not counted); cache {cache}", flush=True)
    if a.only != "gempack":
        record(run_equilibria(a.dataset, cache, work, a.eq_threads), "warmup")
        if not runs[-1]["ok"]:
            return 1
    if a.only != "equilibria":
        record(run_gempack(a.dataset, a.gtapv7, work), "warmup")
        if not runs[-1]["ok"]:
            return 1

    for i in range(1, a.rounds + 1):
        order = ("gempack", "equilibria") if i % 2 else ("equilibria", "gempack")
        for tool in (a.only,) if a.only else order:
            if tool == "gempack":
                record(run_gempack(a.dataset, a.gtapv7, work), f"round {i}")
            else:
                record(
                    run_equilibria(a.dataset, cache, work, a.eq_threads), f"round {i}"
                )

    timed = [r for r in runs if r["label"] != "warmup"]
    g, e = _summary(timed, "gempack"), _summary(timed, "equilibria")
    payload = {"meta": meta, "runs": runs, "gempack": g, "equilibria": e}
    (out / "results.json").write_text(json.dumps(payload, indent=1))
    print()
    for name, s in (("gempack", g), ("equilibria", e)):
        if s["n"]:
            print(f"{name:<10} n={s['n']} mean {s['mean']:.1f} s  median {s['median']:.1f} s"
                  f"  (min {s['min']:.1f}, max {s['max']:.1f})")  # fmt: skip
    if g["n"] and e["n"]:
        verdict = "faster" if e["median"] < g["median"] else "slower"
        print(f"equilibria / gempack (median): {e['median'] / g['median']:.2f} "
              f"-> equilibria is {verdict}")  # fmt: skip
    eq = [r for r in timed if r["tool"] == "equilibria" and r["ok"] and r["phases"]]
    if eq:
        print("\nequilibria exercise by phase (median over the rounds, seconds):")
        names = {k for r in eq for k in r["phases"]}
        med = {k: statistics.median(r["phases"].get(k, 0.0) for r in eq) for k in names}
        for k, v in sorted(med.items(), key=lambda kv: -kv[1])[:15]:
            print(f"  {k:<40} {v:7.2f}")
    print(f"results: {out / 'results.json'}")
    return 0 if all(r["ok"] for r in runs) else 1


if __name__ == "__main__":
    sys.exit(main())
