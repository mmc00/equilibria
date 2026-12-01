"""Measure SIMPLE against every recorded GEMSIM run (design Task 8, no tolerance).

One run (prints one JSON line)::

    uv run python scripts/horridge_simple/measure_gemsim_gap.py --run horridge_simple/prod_fixcap

All 27 runs, one at a time, each in its own process under ``/usr/bin/time -l``
(wall time and peak memory), then the table::

    uv run python scripts/horridge_simple/measure_gemsim_gap.py --all [--out measurement.md]

``--max-seconds`` and ``--max-rss-gb`` stop the loop after the first run that
passes either (the Mac must not be saturated); the table then has the runs done.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = (
    ROOT / "specs/templates/horridge_simple/changes/archive/2026-12-01-simple-levels-template/measurement.md"
)


def one(dataset: str, experiment: str) -> dict:
    from equilibria.templates.horridge_simple.parity import compare_run, gemsim_accuracy
    from equilibria.templates.horridge_simple.template import run_exercise

    t0 = time.perf_counter()
    ex = run_exercise(dataset, experiment)
    solved = time.perf_counter() - t0
    gaps = compare_run(ex.model, dataset, experiment)
    by_var = sorted(
        ((k, v[0]) for k, v in gaps.by_var.items()), key=lambda kv: -abs(kv[1].value)
    )
    return {
        "dataset": dataset,
        "experiment": experiment,
        "codes": {p: c["code"] for p, c in (ex.codes or {}).items()},
        "residual": {p: c["residual"] for p, c in (ex.codes or {}).items()},
        "solve_seconds": solved,
        "points": vars(gaps.points),
        "rel": vars(gaps.rel),
        "values": {k: float(v) if k != "cell" else v for k, v in vars(gaps.values).items()},
        "next_worst": [(k, g.cell, g.value) for k, g in by_var[1:4]],
        "compared": gaps.compared,
        "excluded": gaps.excluded,
        "pending": gaps.pending,
        "xgdp": vars(gaps.by_var["xgdp"][0]) if "xgdp" in gaps.by_var else None,
        "gemsim_accuracy": gemsim_accuracy(dataset, experiment),
    }


def runs() -> list[tuple[str, str]]:
    from equilibria.templates.horridge_simple.cmf import experiments
    from equilibria.templates.horridge_simple.data import DATASETS

    return [(d, e) for d in DATASETS for e in experiments(d)]


def measured(dataset: str, experiment: str) -> dict:
    """``--run`` in a child process under ``/usr/bin/time -l``."""
    cmd = ["/usr/bin/time", "-l", sys.executable, __file__, "--run", f"{dataset}/{experiment}"]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=False)
    wall = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"{dataset}/{experiment} failed:\n{proc.stderr[-3000:]}")
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    rss = re.search(r"(\d+)\s+maximum resident set size", proc.stderr)
    out["wall_seconds"] = wall
    out["max_rss_bytes"] = int(rss.group(1)) if rss else None
    return out


def _g(x: float) -> str:
    return f"{x:.2e}"


def _xgdp(r: dict) -> str:
    x = r.get("xgdp")
    if not x:
        return "pending | | "
    return f"{x['ours']:.7f} | {x['ref']:.7f} | {_g(x['value'])}"


def _pass(r: dict) -> str:
    from equilibria.templates.horridge_simple.parity import (
        TOL_POINTS,
        TOL_REL,
        TOL_VALUES,
    )

    ok = (
        abs(r["points"]["value"]) <= TOL_POINTS
        and abs(r["rel"]["value"]) <= TOL_REL
        and abs(r["values"]["value"]) <= TOL_VALUES
    )
    return "yes" if ok else "**no**"


def table(results: list[dict], sha: str) -> str:
    lines = [
        "# SIMPLE against GEMSIM: measured gaps (design Task 8)",
        "",
        f"Measured at `{sha}` by `scripts/horridge_simple/measure_gemsim_gap.py --all`.",
        "Tolerance (maintainer, design Decision 11): 1e-4 points and 1e-6 relative per",
        "cell, updated values 2e-6 relative (`parity.TOL_*`); **pass** applies it.",
        "",
        "Per run, over every cell of the 25 mapped TABLO variables:",
        "",
        "- **points**: our percent change minus GEMSIM's (`sl4dump.har`), in",
        "  percentage points (`delB`: in its own units), worst cell;",
        "- **rel**: our shock level minus the reference level `check*(1+x/100)`,",
        "  over the reference level, worst cell;",
        "- **values**: `updated.har` USE and FACT against the HAR value times our",
        "  `(P*Q)(shock)/(P*Q)(check)`, relative, worst cell;",
        "- **excluded**: cells with a zero base level (ID01 cells), not compared;",
        "- **GEMSIM**: its console's accuracy summary for the linearised",
        "  variables, `n@k` = n results judged accurate to k figures;",
        "- **xgdp**: ours (Tornqvist chain over 32 solves, design Decision 1),",
        "  GEMSIM's, and the gap in points (also inside **points**).",
        "",
        "| dataset | experiment | points | worst cell | rel | worst cell | values | worst cell | compared / excluded | GEMSIM | xgdp ours | xgdp GEMSIM | xgdp gap | pass | wall s | RSS MB |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in results:
        rss = r.get("max_rss_bytes")
        lines.append(
            f"| {r['dataset']} | {r['experiment']} | {_g(r['points']['value'])} | "
            f"`{r['points']['cell']}` | {_g(r['rel']['value'])} | `{r['rel']['cell']}` | "
            f"{_g(r['values']['value'])} | `{r['values']['cell']}` | "
            f"{r['compared']} / {r['excluded']} | {r['gemsim_accuracy']} | "
            f"{_xgdp(r)} | {_pass(r)} | "
            f"{r.get('wall_seconds', float('nan')):.1f} | "
            f"{(rss or 0) / 2**20:.0f} |"
        )
    lines += ["", "## Next worst variables per run (points)", ""]
    for r in results:
        nxt = "; ".join(f"`{cell}` {_g(v)}" for _, cell, v in r["next_worst"])
        lines.append(f"- {r['dataset']}/{r['experiment']}: {nxt}")
    lines += ["", "## Solver status", ""]
    for r in results:
        codes = ", ".join(f"{p} {c}" for p, c in r["codes"].items())
        lines.append(f"- {r['dataset']}/{r['experiment']}: {codes}")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", help="dataset/experiment")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", help="comma-separated datasets for --all")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--max-seconds", type=float, default=120.0)
    ap.add_argument("--max-rss-gb", type=float, default=2.0)
    a = ap.parse_args()
    if a.run:
        dataset, experiment = a.run.split("/")
        print(json.dumps(one(dataset, experiment)))
        return
    if not a.all:
        ap.error("--run or --all")
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
        text=True, check=True,
    ).stdout.strip()  # fmt: skip
    only = set(a.only.split(",")) if a.only else None
    results = []
    for dataset, experiment in runs():
        if only and dataset not in only:
            continue
        r = measured(dataset, experiment)
        results.append(r)
        print(
            f"{dataset}/{experiment}: points {_g(r['points']['value'])} "
            f"{r['points']['cell']}, rel {_g(r['rel']['value'])}, "
            f"{r['wall_seconds']:.1f} s, {(r['max_rss_bytes'] or 0) / 2**20:.0f} MB",
            flush=True,
        )
        a.out.write_text(table(results, sha))
        if r["wall_seconds"] > a.max_seconds or (r["max_rss_bytes"] or 0) > a.max_rss_gb * 2**30:
            print(f"stop: {dataset}/{experiment} passed the time or memory cap", flush=True)
            break


if __name__ == "__main__":
    main()
