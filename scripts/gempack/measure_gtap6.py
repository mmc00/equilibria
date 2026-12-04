"""Measure GTAP 6.2 against every recorded GEMSIM run (design Task 10).

Writes the table of the GTAP 6.2 measurement (``specs/templates/gtap6/changes/
archive/2026-12-03-gtap6-levels-template/measurement.md``):
per run, the worst gap of each kind of variable, the Fisher variant's gaps,
time and memory. Run with the ``eq-mumps`` Python (PyMUMPS, for the default
solver ``newton_relative``) from the repository root, ``PYTHONPATH=src``.

One run, its JSON written to ``<dir>/<dataset>.<experiment>.json`` (progress
on stderr)::

    python scripts/gempack/measure_gtap6.py run gtap6_10x7 tariff_unemp --dir <dir>
    python scripts/gempack/measure_gtap6.py run gtap6_20x41 tariff_unemp --dir <dir> \\
        --steps 4,8 --no-fisher        # Richardson over K = 4 and 8, no Fisher

Every run of the named datasets, one at a time, each in a child process under
``/usr/bin/time -l`` (its log at ``<dir>/<dataset>.<experiment>.log``) and a
watchdog that kills the process tree past ``--max-rss-gb`` (sampled every
5 s) or ``--max-minutes``; then the table::

    python scripts/gempack/measure_gtap6.py all --dir <dir> --only gtap6_3x3,gtap6_10x7
    python scripts/gempack/measure_gtap6.py table --dir <dir> --sha <sha> --date <date>

gtap6_20x41 takes about 14 minutes and 9 GB per run (K = 2, K = 4 and Fisher):
never two runs at once, never on a machine without that headroom.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATASETS = ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")
SHORT = {"gtap6_3x3": "3x3", "gtap6_10x7": "10x7", "gtap6_20x41": "20x41"}


def _worst(g: Any) -> list:
    return [g.value, g.cell]


def run_one(
    dataset: str,
    experiment: str,
    out: Path,
    steps: tuple[int, int],
    fisher: bool,
    paths: bool,
) -> dict:
    """One run: Richardson over the ``steps`` paths (``paths``) and the Fisher
    variant (``fisher``), each compared with ``compare_run``; the JSON is
    rewritten after every solved period so a killed run leaves its progress."""
    from equilibria.templates.gtap6.data import load_gtap6
    from equilibria.templates.gtap6.parity import (
        compare_run,
        path_states,
        richardson_run,
    )
    from equilibria.templates.gtap6.recipe import newton_relative
    from equilibria.templates.gtap6.reports import results
    from equilibria.templates.gtap6.template import run_exercise

    t0 = time.time()
    rep: dict[str, Any] = {
        "dataset": dataset,
        "run": experiment,
        "steps": list(steps),
        "paths": [],
    }

    def dump() -> None:
        out.write_text(json.dumps(rep, indent=1, default=float))

    def make() -> Any:
        inner = newton_relative()
        p: dict[str, Any] = {"start": time.time() - t0, "periods": []}
        rep["paths"].append(p)

        def solve(pm: Any) -> str:
            if not p["periods"]:
                p["build_s"] = time.time() - t0 - p["start"]
            code = inner(pm)
            st = dict(inner.stats[-1])  # type: ignore[attr-defined]
            st["status"] = code
            p["periods"].append(st)
            print(
                f"[run] {dataset}/{experiment} path {len(rep['paths'])} period "
                f"{len(p['periods'])}: nit={st['nit']} rel={st['rel']:.2e} "
                f"{st['seconds']:.1f} s, wall {time.time() - t0:.0f} s, {code}",
                file=sys.stderr,
                flush=True,
            )
            dump()
            return code

        return solve

    d = load_gtap6(dataset)
    if paths:
        ours, values = richardson_run(dataset, experiment, steps=steps, solver=make)
        # the measured gaps against the recorded run as it is (no exception)
        g = compare_run(ours, d, dataset, experiment, values=values, exceptions={})
        # the maintainer's tolerance with its documented exceptions
        tol = compare_run(ours, d, dataset, experiment, values=values)
        rep["paths_s"] = time.time() - t0
        rep["gap"] = {
            "pts": _worst(g.worst(("pct", "div"))),
            "rel": _worst(g.worst(("pct", "div"), "rel")),
            "chg_rel": _worst(g.worst(("chg",), "rel")),
            "chg_pts": _worst(g.worst(("chg",))),
            "lin_abs": _worst(g.worst(("lin",))),
            "lin_rel": _worst(g.worst(("lin",), "rel")),
            "value": _worst(g.worst_value()),
        }
        rep["exceptions"] = {
            c: [gap.value, bound] for c, (gap, bound) in tol.exceptions.items()
        }
        rep["identity_cells"] = tol.identity_cells
        rep["over_tolerance"] = tol.over_tolerance()
        rep["compared"] = sum(v.compared for v in g.by_var.values())
        rep["excluded"] = sum(v.excluded for v in g.by_var.values())
        dump()
    if fisher:
        t = time.time()
        ex = run_exercise(dataset, experiment, steps=1, divisia="fisher", solver=make())
        cal = ex.template.calibration()
        res = results(path_states(ex.model, cal), cal)
        del ex
        gf = compare_run(res, d, dataset, experiment, exceptions={})
        rep["fisher"] = {
            "lvl": _worst(gf.worst(("pct",))),
            "div": _worst(gf.worst(("div",))),
            "s": time.time() - t,
        }
    rep["total_s"] = time.time() - t0
    dump()
    return rep


def _tree_rss_kb(root: int) -> int:
    """Resident memory of ``root`` and all its descendants (``ps``)."""
    rows = subprocess.run(
        ["ps", "-A", "-o", "pid=,ppid=,rss="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.split("\n")
    kids: dict[int, list[int]] = {}
    rss: dict[int, int] = {}
    for line in rows:
        parts = line.split()
        if len(parts) == 3:
            pid, ppid, kb = (int(x) for x in parts)
            kids.setdefault(ppid, []).append(pid)
            rss[pid] = kb
    total, todo = 0, [root]
    while todo:
        p = todo.pop()
        total += rss.get(p, 0)
        todo += kids.get(p, [])
    return total


def run_all(
    folder: Path, only: list[str], max_rss_gb: float, max_minutes: float
) -> None:
    from equilibria.templates.gtap6.cmf import experiments

    for ds in only:
        for ex in experiments(ds):
            log = folder / f"{ds}.{ex}.log"
            cmd = [
                "/usr/bin/time",
                "-l",
                sys.executable,
                __file__,
                "run",
                ds,
                ex,
                "--dir",
                str(folder),
            ]
            t0 = time.time()
            with log.open("w") as fh:
                proc = subprocess.Popen(
                    cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT
                )
                killed = ""
                while proc.poll() is None:
                    kb = _tree_rss_kb(proc.pid)
                    if kb > max_rss_gb * 2**20 or time.time() - t0 > max_minutes * 60:
                        killed = f"watchdog: {kb / 2**20:.1f} GB, {(time.time() - t0) / 60:.1f} min"
                        proc.kill()
                        break
                    time.sleep(5)
                proc.wait()
            print(
                f"{ds}/{ex}: rc {proc.returncode}, {(time.time() - t0) / 60:.2f} min {killed}",
                flush=True,
            )
            if killed:
                return


def _e(x: float, p: int = 1) -> str:
    return f"{x:.{p}e}"


def _time_log(log: Path) -> tuple[float, int, int]:
    """Wall seconds, maximum RSS and peak footprint (bytes) from ``time -l``."""
    if not log.exists():
        return float("nan"), 0, 0
    t = log.read_text()
    real = re.search(r"([\d.]+) real", t)
    rss = re.search(r"(\d+)\s+maximum resident", t)
    fp = re.search(r"(\d+)\s+peak memory footprint", t)
    return (
        float(real.group(1)) if real else float("nan"),
        int(rss.group(1)) if rss else 0,
        int(fp.group(1)) if fp else 0,
    )


def table(folder: Path, sha: str, date: str) -> str:
    """The measurement table (and the 20x41 Newton steps) from the JSONs."""
    from equilibria.templates.gtap6.cmf import experiments

    rows, fails, steps20, comp, over = [], [], [], {}, []
    for ds in DATASETS:
        short = SHORT[ds]
        for r in experiments(ds):
            j = folder / f"{ds}.{r}.json"
            if not j.exists():
                continue
            d = json.loads(j.read_text())
            real, rss, fp = _time_log(folder / f"{ds}.{r}.log")
            if "gap" not in d:
                last = (
                    d["paths"][-1]["periods"][-1]
                    if d["paths"] and d["paths"][-1]["periods"]
                    else {}
                )
                fails.append(f"{short}/{r}: stopped ({last.get('status', 'killed')})")
                continue
            comp[short] = (d["compared"], d["excluded"])
            if d.get("over_tolerance"):
                over.append(f"{short}/{r}: " + "; ".join(d["over_tolerance"]))
            g, f = d["gap"], d.get("fisher")
            fis = (
                f"{_e(f['lvl'][0])} {f['lvl'][1]} | {_e(f['div'][0])}"
                if f
                else "not run | not run"
            )
            rows.append(
                f"| {short}/{r} | {_e(g['pts'][0], 2)} {g['pts'][1]} | {_e(g['rel'][0])} | "
                f"{_e(g['chg_rel'][0])} {g['chg_rel'][1]} | {_e(g['lin_abs'][0])} {g['lin_abs'][1]} | "
                f"{_e(g['lin_rel'][0])} | {_e(g['value'][0])} | {fis} | {real / 60:.2f} | "
                f"{rss / 2**30:.2f} | {fp / 2**30:.2f} |"
            )
            if ds == "gtap6_20x41":
                cells = " | ".join(
                    f"{p.get('build_s', 0) / 60:.1f} min; "
                    + ",".join(str(q["nit"]) for q in p["periods"])
                    for p in d["paths"]
                )
                steps20.append(f"| {r} | {cells} |")
    c = {k: comp.get(k, ("?", "?")) for k in SHORT.values()}
    out = [
        f"Measured at **{sha}** (clean tree), {date}, one run at a time "
        "(`scripts/gempack/measure_gtap6.py all`).",
        f"Compared cells: {c['3x3'][0]} on 3x3, {c['10x7'][0]} on 10x7, {c['20x41'][0]} on 20x41; "
        f"excluded (zero base data): {c['3x3'][1]}, {c['10x7'][1]}, {c['20x41'][1]}.",
        "",
        "| run | pct+div pts | rel | chg rel (cell) | lin abs (cell) | lin rel | updated.har "
        "| Fisher lvl pts | Fisher 1-step div pts | min | max RSS | footprint |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    if fails:
        out += ["", "Runs that did not finish: " + "; ".join(fails) + "."]
    out += [
        "",
        "Past the tolerance (`parity.over_tolerance`, exceptions applied): "
        + ("; ".join(over) if over else "none")
        + ".",
    ]
    if steps20:
        out += [
            "",
            "gtap6_20x41: build time before the first solve, and Newton steps per period "
            "(check, then the steps), per path:",
            "",
            "| run | K = 2 | K = 4 | Fisher |",
            "|---|---|---|---|",
            *steps20,
        ]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="one run to <dir>/<dataset>.<experiment>.json")
    r.add_argument("dataset", choices=DATASETS)
    r.add_argument("experiment")
    r.add_argument("--dir", type=Path, required=True)
    r.add_argument(
        "--steps", default="2,4", help="the two path lengths K,2K (default 2,4)"
    )
    r.add_argument("--no-fisher", action="store_true")
    r.add_argument("--fisher-only", action="store_true")
    a_ = sub.add_parser(
        "all", help="every run of --only, one at a time, under a watchdog"
    )
    a_.add_argument("--dir", type=Path, required=True)
    a_.add_argument("--only", default="gtap6_3x3,gtap6_10x7")
    a_.add_argument("--max-rss-gb", type=float, default=11.0)
    a_.add_argument("--max-minutes", type=float, default=30.0)
    t = sub.add_parser("table", help="the markdown table from <dir>")
    t.add_argument("--dir", type=Path, required=True)
    t.add_argument("--sha", required=True)
    t.add_argument("--date", required=True)
    a = ap.parse_args()
    if a.cmd == "run":
        k = tuple(int(x) for x in a.steps.split(","))
        if len(k) != 2 or k[1] != 2 * k[0]:
            ap.error("--steps takes K,2K")
        a.dir.mkdir(parents=True, exist_ok=True)
        out = a.dir / f"{a.dataset}.{a.experiment}.json"
        rep = run_one(
            a.dataset,
            a.experiment,
            out,
            (k[0], k[1]),
            not a.no_fisher,
            not a.fisher_only,
        )
        print(
            "[run] done",
            json.dumps({k: rep.get(k) for k in ("gap", "fisher")}, default=float),
            file=sys.stderr,
        )
    elif a.cmd == "all":
        a.dir.mkdir(parents=True, exist_ok=True)
        run_all(a.dir, a.only.split(","), a.max_rss_gb, a.max_minutes)
    else:
        print(table(a.dir, a.sha, a.date), end="")


if __name__ == "__main__":
    main()
