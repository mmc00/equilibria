"""Write the MANAGE parity matrix (docs/site/guide/manage_parity_matrix.md).

Runs ``equilibria.manage.replicate`` on every recorded GAMS run (the baseline and
the five shocks of ``data/manage/gha_gtap9_shocks``) and writes one row per run
between the page's markers: the cells within the ``manage`` map's tolerance in
each year, the worst gap, the steps and the sign check. About 2 minutes in all.

    PYTHONPATH=src:. python scripts/manage/parity_matrix.py
"""

from __future__ import annotations

import time
from pathlib import Path

from equilibria.manage import SHOCKS, experiments, replicate

ROOT = Path(__file__).resolve().parents[2]
PAGE = ROOT / "docs" / "site" / "guide" / "manage_parity_matrix.md"
BEGIN, END = "<!-- matrix:begin -->", "<!-- matrix:end -->"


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


def main() -> None:
    text = PAGE.read_text(encoding="utf-8")
    head, rest = text.split(BEGIN)
    _, tail = rest.split(END)
    lines = []
    for experiment in experiments():
        line = row(experiment)
        print(line, flush=True)
        lines.append(line)
    header = (
        "| Run | Steps | Cells within, 2014 | Cells within, 2015 | Worst gap (relative) "
        "| Sign changes | Status | Minutes |\n|---|---|---|---|---|---|---|---|\n"
    )
    PAGE.write_text(
        f"{head}{BEGIN}\n{header}" + "\n".join(lines) + f"\n{END}{tail}",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
