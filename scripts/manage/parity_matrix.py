"""Write the MANAGE parity matrix (docs/site/guide/manage_parity_matrix.md).

Runs ``equilibria.manage.replicate`` on every recorded GAMS run and writes one row
per run between the page's markers. The runs of 2015 (the baseline and the five
shocks of ``data/manage/gha_gtap9_shocks``) go on Pyomo: the cells within the
``manage`` map's tolerance in each year, the worst gap, the steps and the sign
check, about 2 minutes in all. With ``--years``, the runs to 2030 instead, on JAX and
two at a time: about 5 minutes.

    PYTHONPATH=src:. python scripts/manage/parity_matrix.py [--years]
"""

from __future__ import annotations

import argparse
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from equilibria.manage import SHOCKS, experiments, replicate
from equilibria.manage._replicate import YEAR_RUNS

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "site" / "guide" / "manage_parity_matrix.md"
BEGIN, END = "<!-- matrix:begin -->", "<!-- matrix:end -->"
YEARS_BEGIN, YEARS_END = "<!-- years:begin -->", "<!-- years:end -->"


def row(experiment: str) -> str:
    started = time.perf_counter()
    r = replicate(experiment)
    minutes = (time.perf_counter() - started) / 60
    cells = [
        f"{o['passed']}/{o['cells']}"
        for o in (r.reports[y].overall for y in ("2014", "2015"))
    ]
    worst = max(
        (rep.overall for rep in r.reports.values()), key=lambda o: o["max"] or 0.0
    )
    where = ""
    if worst["max_variable"]:
        period, index = worst["max_cell"]  # the year, then the GAMS key
        where = f"`{worst['max_variable']}({','.join(index)})` ({period})"
    steps = SHOCKS[experiment].steps if experiment in SHOCKS else 1
    status = "within" if not r.over_tolerance() else f"{len(r.over_tolerance())} over"
    return (
        f"| {experiment} | {steps} | {cells[0]} | {cells[1]} | {worst['max']:.1e} {where} "
        f"| {r.flips} | {status} | {minutes:.2f} |"
    )


def years_row(experiment: str) -> str:
    r = replicate(experiment, backend="family")
    overall = [rep.overall for rep in r.reports.values()]
    within, cells = (sum(o[k] for o in overall) for k in ("passed", "cells"))
    over = "; ".join(
        f"`{var}` ({year}), {gap:.1e}" for year, var, *_, gap, _ in r.over_tolerance()
    )
    years = list(r.reports)
    return (
        f"| {experiment} | {years[0]} to {years[-1]} | {within}/{cells} "
        f"| {over or 'none'} | {r.flips} |"
    )


def write(begin: str, end: str, header: str, lines: list[str]) -> None:
    text = PAGE.read_text(encoding="utf-8")
    head, rest = text.split(begin)
    _, tail = rest.split(end)
    PAGE.write_text(
        f"{head}{begin}\n{header}" + "\n".join(lines) + f"\n{end}{tail}",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--years", action="store_true", help="the runs to 2030, on JAX")
    if parser.parse_args().years:
        spawn = multiprocessing.get_context("spawn")  # JAX does not survive a fork
        with ProcessPoolExecutor(2, mp_context=spawn) as pool:
            lines = list(pool.map(years_row, YEAR_RUNS))
        header = (
            "| Run | Years | Cells within | Over the tolerance | Sign changes |\n"
            "|---|---|---|---|---|\n"
        )
        write(YEARS_BEGIN, YEARS_END, header, lines)
        return
    lines = []
    for experiment in (e for e in experiments() if e not in YEAR_RUNS):
        line = row(experiment)
        print(line, flush=True)
        lines.append(line)
    header = (
        "| Run | Steps | Cells within, 2014 | Cells within, 2015 | Worst gap (relative) "
        "| Sign changes | Status | Minutes |\n|---|---|---|---|---|---|---|---|\n"
    )
    write(BEGIN, END, header, lines)


if __name__ == "__main__":
    main()
