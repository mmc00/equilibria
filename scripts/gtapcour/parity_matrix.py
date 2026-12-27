"""Write the GTAPCOUR parity matrix (docs/site/guide/gtapcour_parity_matrix.md).

Runs ``equilibria.gtapcour.replicate`` on every recorded GEMPACK run on JAX
(``family``: matches Pyomo within 1e-9, each run one Hermite path of 8 nodes,
0.09 to 0.30 minutes a run, every run with no exception) and writes one row per run between the
page's markers: the worst percent cell, the worst updated value and whether
the run is within the parity tests' tolerance. Every dataset of ``DATASETS``
(gtapcour_28x3, then gtapcour_3x3 and gtapcour_10x10, MAR-290). About 7
minutes in all. A second table, between its own markers, holds the chains of
``CHAINS`` (``periods.chain_run``: period 2 run on the database period 1
left, compared with gtapcour.exe's chain; MAR-290 part 4), about 0.6 minutes.

    PYTHONPATH=src:. python scripts/gtapcour/parity_matrix.py
    PYTHONPATH=src:. python scripts/gtapcour/parity_matrix.py --chains-only
"""

from __future__ import annotations

import argparse
import tempfile
import time
from pathlib import Path

from equilibria.gtapcour import experiments, replicate
from equilibria.sources import reference
from equilibria.templates.gtapcour.cmf import CLOSURES, MAIN_STEPS
from equilibria.templates.gtapcour.data import load_gtapcour
from equilibria.templates.gtapcour.parity import (
    NODES,
    TOL_POINTS,
    TOL_REL,
    TOL_VALUES,
    RunGaps,
    compare_run,
)
from equilibria.templates.gtapcour.periods import chain_run

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "site" / "guide" / "gtapcour_parity_matrix.md"
BEGIN, END = "<!-- matrix:begin -->", "<!-- matrix:end -->"
DATASETS, BACKEND = ("gtapcour_28x3", "gtapcour_3x3", "gtapcour_10x10"), "family"
CHAIN_BEGIN, CHAIN_END = "<!-- chains:begin -->", "<!-- chains:end -->"
# (dataset, period 1, period 2): the chains recorded by data/gtapcour_periods
CHAINS: tuple[tuple[str, str, str], ...] = (
    ("gtapcour_10x10", "ftenfenr", "ftenfenr_prod"),
    ("gtapcour_10x10", "ftnefenr", "ftnefenr_prod"),
)


def split(experiment: str) -> tuple[str, str]:
    """``endow_enfenr`` -> (endow, enfenr); ``ftenfenr`` -> (ft, enfenr)."""
    for closure in CLOSURES:
        if experiment.endswith(closure):
            return experiment[: -len(closure)].rstrip("_"), closure
    raise ValueError(f"{experiment}: no closure suffix")


def cells(gaps: RunGaps) -> str:
    """The worst percent cell, the worst value and the status of a row."""
    pct = gaps.worst(("pct", "div"))
    val = gaps.worst_value()
    over = gaps.over_tolerance()
    status = "within" if not over else f"{len(over)} over"
    return (
        f"{abs(pct.value):.1e} `{pct.cell}` | {abs(val.value):.1e} `{val.cell}` "
        f"| {status}"
    )


def row(dataset: str, experiment: str) -> str:
    started = time.perf_counter()
    gaps = replicate(dataset, experiment, backend=BACKEND)
    minutes = (time.perf_counter() - started) / 60
    shock, closure = split(experiment)
    return (
        f"| `{dataset}` | {shock} | {closure} | {NODES} | {cells(gaps)} "
        f"| {minutes:.2f} |"
    )


def chain_row(dataset: str, first: str, second: str) -> str:
    started = time.perf_counter()
    ref = reference(dataset, "gempack", experiment=second, steps=MAIN_STEPS)
    with tempfile.TemporaryDirectory() as tmp:
        ours, values, ends, folder = chain_run(
            dataset, first, ref / "run.cmf", Path(tmp) / "period1"
        )
        gaps = compare_run(ours, load_gtapcour(folder), folder, second, values,
                           ends, exceptions={}, reference=ref)  # fmt: skip
    minutes = (time.perf_counter() - started) / 60
    shock1, closure = split(first)
    shock2 = second.removeprefix(first).strip("_")
    return (
        f"| `{dataset}` | {shock1} → {shock2} | {closure} | {NODES} | {cells(gaps)} "
        f"| {minutes:.2f} |"
    )


def replace_between(text: str, begin: str, end: str, body: str) -> str:
    head, rest = text.split(begin)
    _, tail = rest.split(end)
    return f"{head}{begin}\n{body}{end}{tail}"


def chains_table() -> str:
    lines = []
    for dataset, first, second in CHAINS:
        line = chain_row(dataset, first, second)
        print(line, flush=True)
        lines.append(line)
    header = (
        "| Dataset | Shocks (period 1 → 2) | Closure | Hermite nodes "
        "| Worst percent cell of period 2 (points) "
        f"| Worst updated value of period 2 (relative, bound {TOL_VALUES:g}) "
        "| Status | Minutes (both periods) |\n|---|---|---|---|---|---|---|---|\n"
    )
    return header + "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--chains-only", action="store_true",
                    help="regenerate the chains table only")  # fmt: skip
    args = ap.parse_args(argv)
    text = PAGE.read_text(encoding="utf-8")
    if not args.chains_only:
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
        text = replace_between(
            text, BEGIN, END, header + "\n".join(lines) + "\n" + note
        )
    text = replace_between(text, CHAIN_BEGIN, CHAIN_END, chains_table())
    PAGE.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
