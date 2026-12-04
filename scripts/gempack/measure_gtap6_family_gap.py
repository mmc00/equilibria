"""How far GTAP 6.2 lands from GEMSIM, per backend, and how far the family
(JAX) backend lands from Pyomo, per run and period.

``run`` does one recorded run on one backend in this process: the K = 2 and
K = 4 paths, Richardson-combined and compared with GEMSIM by
``parity.compare_run`` (the parity test's metric and bounds, unchanged), and
saves every cell of every period of both paths, the Richardson reports, the
worst gaps, the wall time and the process's peak memory. One process per run,
so the peak is the run's. ``table`` reads the saved runs and prints, per run,
the worst gap to GEMSIM per backend (percent/Divisia points, updated.har
values) and the worst gap family vs Pyomo per period (variable and cell). It
measures; it sets no tolerance.

    # Pyomo needs PyMUMPS (newton_relative); the eq-mumps Python has it and jax
    PY="env PYTHONPATH=src /opt/homebrew/envs/eq-mumps/bin/python"
    $PY scripts/gempack/measure_gtap6_family_gap.py run gtap6_3x3 tariff_std pyomo OUT
    uv run python scripts/gempack/measure_gtap6_family_gap.py run gtap6_3x3 tariff_std family OUT
    uv run python scripts/gempack/measure_gtap6_family_gap.py table OUT
"""

from __future__ import annotations

import gc
import pickle
import resource
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.templates.gtap6.cmf import experiments
from equilibria.templates.gtap6.data import load_gtap6
from equilibria.templates.gtap6.parity import (
    _STATE_OF,
    VALUE_HEADERS,
    compare_run,
    path_states,
    value_growth,
)
from equilibria.templates.gtap6.reports import percent, results, richardson
from equilibria.templates.gtap6.template import run_exercise

STEPS = (2, 4)


def _linsolve() -> str:
    try:
        import mumps  # noqa: F401  # ty: ignore[unresolved-import]
    except ImportError:
        return "direct"
    return "mumps"


def run(dataset: str, experiment: str, backend: str, out: Path) -> None:
    t0 = time.perf_counter()
    cells: dict[int, dict[str, dict[tuple, float]]] = {}
    rs, growth, base, codes = [], [], {}, {}
    for k in STEPS:
        ex = run_exercise(dataset, experiment, steps=k, backend=backend)  # type: ignore[arg-type]
        m = ex.model
        codes[k] = {t: o["code"] for t, o in ex.codes.items()}
        cells[k] = {
            t: {(n, i): v for n in m.var_names() for i, v in m.values(n, t).items()}
            for t in m.periods
        }
        cal = ex.template.calibration()
        states = path_states(m, cal)
        rs.append(results(states, cal))
        growth.append(value_growth(states[0], states[-1]))
        base = {h: np.array(_STATE_OF[h](states[0])) for h in VALUE_HEADERS}
        del ex, m, states
        gc.collect()
    seconds = time.perf_counter() - t0
    values = {h: (base[h], (4.0 * growth[1][h] - growth[0][h]) / 3.0)
              for h in VALUE_HEADERS}  # fmt: skip
    ours = richardson(rs[0], rs[1])
    gaps = compare_run(ours, load_gtap6(dataset), dataset, experiment, values=values)
    pts = gaps.worst(("pct", "div"))
    val = gaps.worst_value()
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS
    rec = {
        "dataset": dataset, "experiment": experiment, "backend": backend,
        "linsolve": _linsolve(), "python": sys.executable, "codes": codes,
        "seconds": seconds, "peak_bytes": peak,
        "pts": (pts.value, pts.cell), "val": (val.value, val.cell),
        "over": gaps.over_tolerance(),
        "report": {n: percent(kind, np.asarray(raw, dtype=float))
                   for n, (kind, raw) in ours.items()},
        "cells": cells,
    }  # fmt: skip
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{dataset}-{experiment}-{backend}.pkl", "wb") as fh:
        pickle.dump(rec, fh, protocol=5)
    print(
        f"{dataset} {experiment} {backend} ({rec['linsolve']}): "
        f"{seconds / 60:.2f} min, peak {peak / 2**30:.2f} GiB, "
        f"pts {pts.value:+.2e} {pts.cell}, val {val.value:+.2e} {val.cell}, "
        f"over {len(rec['over'])}"
    )


def _gap(a: dict[tuple, float], b: dict[tuple, float]) -> tuple[float, Any, float, Any]:
    """Worst ``|a - b| / max(|b|, 1)`` and worst ``|a - b| / |b|`` (b != 0),
    each with its cell; ``b`` is Pyomo."""
    mixed, mcell, rel, rcell = 0.0, None, 0.0, None
    for k, y in b.items():
        x = a[k]
        d = abs(x - y)
        if d / max(abs(y), 1.0) > mixed:
            mixed, mcell = d / max(abs(y), 1.0), k
        if y and d / abs(y) > rel:
            rel, rcell = d / abs(y), k
    return mixed, mcell, rel, rcell


def table(out: Path) -> None:
    for dataset in ("gtap6_3x3", "gtap6_10x7"):
        for experiment in experiments(dataset):
            got = {}
            for backend in ("pyomo", "family"):
                p = out / f"{dataset}-{experiment}-{backend}.pkl"
                if p.exists():
                    got[backend] = pickle.loads(p.read_bytes())
            if not got:
                continue
            print(f"\n== {dataset} {experiment}")
            for backend, r in got.items():
                print(
                    f"  {backend:6} ({r['linsolve']:6}) "
                    f"{r['seconds'] / 60:5.2f} min  peak {r['peak_bytes'] / 2**30:5.2f} GiB  "
                    f"GEMSIM pts {r['pts'][0]:+.2e} {r['pts'][1]}  "
                    f"val {r['val'][0]:+.2e} {r['val'][1]}  over {len(r['over'])}"
                )
            if len(got) < 2:
                continue
            f, p = got["family"], got["pyomo"]
            for k in STEPS:
                for t, pc in p["cells"][k].items():
                    mixed, mc, rel, rc = _gap(f["cells"][k][t], pc)
                    print(f"  family-pyomo K={k} {t:7} max|d|/max(|p|,1) "
                          f"{mixed:.2e} {mc}  max|d|/|p| {rel:.2e} {rc}")  # fmt: skip
            worst, where, size = 0.0, "", 0.0
            for n, x in p["report"].items():
                x = np.asarray(x, dtype=float)
                d = np.abs(np.asarray(f["report"][n]) - x)
                if d.size and float(d.max()) > worst:
                    worst, where, size = float(d.max()), n, float(np.abs(x).max())
            print(f"  family-pyomo Richardson reports: {worst:.2e} in report "
                  f"units ({where}, whose largest cell is {size:.3g})")  # fmt: skip


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3], sys.argv[4], Path(sys.argv[5]))
    else:
        table(Path(sys.argv[2]))
