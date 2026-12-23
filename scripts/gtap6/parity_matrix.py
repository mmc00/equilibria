"""Write the GTAP 6.2 parity matrix (docs/site/guide/gtap6_parity_matrix.md).

Runs ``equilibria.gtap6.replicate`` on every recorded GEMSIM run and writes one
row per run between the page's markers: the worst percent cell, the worst
updated value and whether the run is within the parity tests' tolerance.
gtap6_3x3 and gtap6_10x7 run on Pyomo. gtap6_20x41 has no GEMSIM run since it
moved to GTAP 10A (MAR-358): a row of a dataset not in ``DATASETS`` is dropped.

    PYTHONPATH=src:. python scripts/gtap6/parity_matrix.py [--only gtap6_3x3]
"""

from __future__ import annotations

import argparse
import re
import time
from pathlib import Path

from equilibria.gtap6 import experiments, replicate
from equilibria.templates.gtap6.cmf import REFERENCE_STEPS
from equilibria.templates.gtap6.parity import TOL_POINTS, TOL_VALUES

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "site" / "guide" / "gtap6_parity_matrix.md"
BEGIN, END = "<!-- matrix:begin -->", "<!-- matrix:end -->"
DATASETS = {"gtap6_3x3": "pyomo", "gtap6_10x7": "pyomo"}


def row(dataset: str, experiment: str, backend: str) -> str:
    started = time.perf_counter()
    gaps = replicate(dataset, experiment, backend=backend)  # type: ignore[arg-type]
    minutes = (time.perf_counter() - started) / 60
    shock, closure = experiment.rsplit("_", 1)
    pct = gaps.worst(("pct", "div"))
    val = gaps.worst_value()
    over = gaps.over_tolerance()
    steps = REFERENCE_STEPS.get((dataset, experiment), "2-4-6")
    notes = []
    n = sum(gaps.identity_cells.values())
    if n:
        notes.append(f"{n} VIWS cells vs VXWD + margins")
    status = "within" if not over else f"{len(over)} over"
    return (
        f"| {dataset} | {shock} | {closure} | Gragg {steps} | {backend} "
        f"| {abs(pct.value):.1e} `{pct.cell}` | {abs(val.value):.1e} `{val.cell}` "
        f"| {status} | {minutes:.1f} | {'; '.join(notes)} |"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        help="one dataset (the other rows are kept; a name not in DATASETS reruns none)",
    )
    args = parser.parse_args()
    text = PAGE.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    old, tail = rest.split(END)
    kept = {
        tuple(c.strip() for c in line.split("|")[1:4]): line
        for line in old.splitlines()
        if line.startswith("| gtap6_") and line.split("|")[1].strip() in DATASETS
    }
    for dataset, backend in DATASETS.items():
        if args.only and dataset != args.only:
            continue
        for experiment in experiments(dataset):
            line = row(dataset, experiment, backend)
            print(line, flush=True)
            shock, closure = experiment.rsplit("_", 1)
            kept[(dataset, shock, closure)] = line
    header = (
        "| Dataset | Shock | Closure | GEMSIM | Backend | Worst percent cell "
        f"(points, bound {TOL_POINTS:g}) | Worst updated value (relative, bound "
        f"{TOL_VALUES:g}) | Status | Minutes | Notes |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    order = list(DATASETS)
    rows = sorted(kept.items(), key=lambda kv: (order.index(kv[0][0]), kv[0][1:]))
    body = header + "\n".join(line for _, line in rows) + "\n"
    PAGE.write_text(f"{head}{BEGIN}\n{body}{END}{tail}", encoding="utf-8")


if __name__ == "__main__":
    main()
