"""Write the GTAPCOUR parity matrix (docs/site/guide/gtapcour_parity_matrix.md).

Runs ``equilibria.gtapcour.replicate`` on every recorded GEMPACK run on JAX
(``family``: matches Pyomo within 1e-9, each run one Hermite path of 8 nodes,
0.09 to 0.30 minutes a run, every run with no exception) and writes one row per run between the
page's markers: the worst percent cell, the worst updated value and whether
the run is within the parity tests' tolerance. Every dataset of ``DATASETS``
(gtapcour_28x3, then gtapcour_3x3 and gtapcour_10x10, MAR-290). About 7
minutes in all.

    PYTHONPATH=src:. python scripts/gtapcour/parity_matrix.py
"""

from __future__ import annotations

import time
from pathlib import Path

from equilibria.gtapcour import experiments, replicate
from equilibria.templates.gtapcour.cmf import CLOSURES
from equilibria.templates.gtapcour.parity import NODES, TOL_POINTS, TOL_REL, TOL_VALUES

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "site" / "guide" / "gtapcour_parity_matrix.md"
BEGIN, END = "<!-- matrix:begin -->", "<!-- matrix:end -->"
DATASETS, BACKEND = ("gtapcour_28x3", "gtapcour_3x3", "gtapcour_10x10"), "family"


def split(experiment: str) -> tuple[str, str]:
    """``endow_enfenr`` -> (endow, enfenr); ``ftenfenr`` -> (ft, enfenr)."""
    for closure in CLOSURES:
        if experiment.endswith(closure):
            return experiment[: -len(closure)].rstrip("_"), closure
    raise ValueError(f"{experiment}: no closure suffix")


def row(dataset: str, experiment: str) -> str:
    started = time.perf_counter()
    gaps = replicate(dataset, experiment, backend=BACKEND)
    minutes = (time.perf_counter() - started) / 60
    shock, closure = split(experiment)
    pct = gaps.worst(("pct", "div"))
    val = gaps.worst_value()
    over = gaps.over_tolerance()
    status = "within" if not over else f"{len(over)} over"
    return (
        f"| `{dataset}` | {shock} | {closure} | {NODES} | {abs(pct.value):.1e} `{pct.cell}` "
        f"| {abs(val.value):.1e} `{val.cell}` | {status} | {minutes:.2f} |"
    )


def main() -> None:
    text = PAGE.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    lines = []
    for dataset in DATASETS:
        for experiment in experiments(dataset):
            line = row(dataset, experiment)
            print(line, flush=True)
            lines.append(line)
    header = (
        "| Dataset | Shock | Closure | Hermite nodes | Worst percent cell (points) "
        f"| Worst updated value (relative, bound {TOL_VALUES:g}) | Status "
        "| Minutes |\n|---|---|---|---|---|---|---|---|\n"
    )
    note = (
        f"\nA percent cell is judged as a level: within {TOL_REL:g} of `1 + x/100`, "
        f"or within {TOL_POINTS:g} points below -90 %.\n"
    )
    body = header + "\n".join(lines) + "\n" + note
    PAGE.write_text(f"{head}{BEGIN}\n{body}{END}{tail}", encoding="utf-8")


if __name__ == "__main__":
    main()
