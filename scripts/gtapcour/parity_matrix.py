"""Write the GTAPCOUR parity matrix (docs/site/guide/gtapcour_parity_matrix.md).

Runs ``equilibria.gtapcour.replicate`` on every recorded GEMPACK run on JAX
(``family``: matches Pyomo within 1e-9, about 0.15 minutes a run, and the
FTA runs pass with no exception there) and writes one row per run between the
page's markers: the worst percent cell, the worst updated value and whether
the run is within the parity tests' tolerance. About 5 minutes in all.

    PYTHONPATH=src:. python scripts/gtapcour/parity_matrix.py
"""

from __future__ import annotations

import time
from pathlib import Path

from equilibria.gtapcour import experiments, replicate
from equilibria.templates.gtapcour.cmf import CLOSURES
from equilibria.templates.gtapcour.parity import TOL_POINTS, TOL_REL, TOL_VALUES, steps_for

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "site" / "guide" / "gtapcour_parity_matrix.md"
BEGIN, END = "<!-- matrix:begin -->", "<!-- matrix:end -->"
DATASET, BACKEND = "gtapcour_28x3", "family"


def split(experiment: str) -> tuple[str, str]:
    """``endow_enfenr`` -> (endow, enfenr); ``ftenfenr`` -> (ft, enfenr)."""
    for closure in CLOSURES:
        if experiment.endswith(closure):
            return experiment[: -len(closure)].rstrip("_"), closure
    raise ValueError(f"{experiment}: no closure suffix")


def row(experiment: str) -> str:
    started = time.perf_counter()
    gaps = replicate(DATASET, experiment, backend=BACKEND)
    minutes = (time.perf_counter() - started) / 60
    shock, closure = split(experiment)
    pct = gaps.worst(("pct", "div"))
    val = gaps.worst_value()
    over = gaps.over_tolerance()
    k, k2 = steps_for(DATASET, experiment, BACKEND)
    status = "within" if not over else f"{len(over)} over"
    return (
        f"| {shock} | {closure} | {k}/{k2} | {abs(pct.value):.1e} `{pct.cell}` "
        f"| {abs(val.value):.1e} `{val.cell}` | {status} | {minutes:.2f} |"
    )


def main() -> None:
    text = PAGE.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    lines = []
    for experiment in experiments(DATASET):
        line = row(experiment)
        print(line, flush=True)
        lines.append(line)
    header = (
        "| Shock | Closure | Steps (K/2K) | Worst percent cell (points) "
        f"| Worst updated value (relative, bound {TOL_VALUES:g}) | Status "
        "| Minutes |\n|---|---|---|---|---|---|---|\n"
    )
    note = (
        f"\nA percent cell is judged as a level: within {TOL_REL:g} of `1 + x/100`, "
        f"or within {TOL_POINTS:g} points below -90 %.\n"
    )
    body = header + "\n".join(lines) + "\n" + note
    PAGE.write_text(f"{head}{BEGIN}\n{body}{END}{tail}", encoding="utf-8")


if __name__ == "__main__":
    main()
