"""``equilibria compare A B --map MAP``: the API of :func:`compare` from the terminal.

It prints the summary per variable and in total; ``--out`` writes the JSON of the report. The
exit code is not 0 only when ``--fail-below PCT`` is given and the % of cells that pass does not
reach it. That % is over every cell the map asks to compare: pairs plus unpaired cells (a missing
cell never passes). The cells that the map excludes are not measured and do not count.

Sources by extension:

- ``.gdx``: GAMS levels (:func:`~equilibria.compare.from_gdx`), plus the parameters that the
  ``divide_by`` of the map needs.
- ``.sl4`` / ``.har``: GEMPACK levels, ``pre`` and ``post``, from the ``.sl4`` itself or from its
  ``.har`` of levels (:func:`~equilibria.compare.from_har`).
- ``.json`` / ``.json.gz``: levels as ``{var: [[[indices..., period], level], ...]}``
  (the same as :func:`~equilibria.compare.from_dict`, in a file).

Exit codes: 0 fine; 1 ``--fail-below`` was not reached; 2 a usage or data error (a map that is not
valid, a source that cannot be read, a missing variable).
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path
from typing import Any

import click

from equilibria.compare.errors import CompareError
from equilibria.compare.mapping import Mapping
from equilibria.compare.report import Report, compare
from equilibria.compare.solution import Solution
from equilibria.compare.sources import from_dict, from_gdx, from_har

FAIL_BELOW_EXIT = 1
ERROR_EXIT = 2


class _CompareFailed(click.ClickException):
    exit_code = ERROR_EXIT


def _read_json(path: Path) -> Any:
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return json.load(fh)


def _load_solution(
    path: Path,
    period_dim: int | None,
    period: str | None,
    *,
    variables: list[str],
    params: list[str] | None = None,
    own_period: bool = False,
) -> Solution:
    """Reads ``path`` by its extension. ``variables`` and ``params`` are the variables and the
    parameters (of ``divide_by``) that the map asks of that side. A GEMPACK ``.sl4`` or ``.har``
    has its own periods (``pre``/``post``): the period options for both sides do not apply to it,
    and the ones for its side (``own_period``) are an error.
    """
    name = path.name.lower()
    if name.endswith((".sl4", ".har")):
        kind = path.suffix.lower()  # ".sl4" or ".har"
        if params:
            raise CompareError(f"{path}: a GEMPACK {kind} has no parameters {params}")
        if own_period:
            raise CompareError(
                f"{path}: a {kind} has its own periods (pre/post); do not use "
                "--a-period*/--b-period* with it"
            )
        return from_har(path, variables=variables)
    if name.endswith(".gdx"):
        return from_gdx(
            path,
            period_dim=period_dim,
            period=period,
            variables=variables,
            params=params,
        )
    if name.endswith((".json", ".json.gz")):
        raw = _read_json(path)
        if not isinstance(raw, dict):
            raise CompareError(f"{path}: expected {{var: [[indices, level], ...]}}")
        data: dict[str, dict[Any, Any]] = {}
        for var in variables:
            if var not in raw:
                raise CompareError(f"{path}: there is no variable {var!r}")
            data[var] = {tuple(k): v for k, v in raw[var]}
        return from_dict(data, period_dim=period_dim, period=period, origin=str(path))
    raise CompareError(
        f"{path}: unknown extension (it can be .gdx, .sl4, .har, .json or .json.gz)"
    )


def _pct(x: float | None) -> str:
    return "-" if x is None else f"{x:.2f}"


def _sci(x: float | None) -> str:
    return "-" if x is None else f"{x:.3e}"


def _cell(variable: str | None, cell: Any) -> str:
    """``period:a.b`` (or ``variable:period:a.b``) of the cell of the maximum."""
    if cell is None:
        return "-"
    text = f"{cell[0]}:{'.'.join(cell[1])}"
    return text if variable is None else f"{variable}:{text}"


def format_summary(report: Report) -> str:
    """The summary as a table: one row per variable and the TOTAL row. ``pass%`` counts the
    unpaired cells as not passing: it is the % of ``--fail-below``.
    """
    th = report.thresholds
    head = (
        ["variable", "cells", "pass%"]
        + [f"<={t:g}" for t in th]
        + ["median", "max", "max_cell", "missing_a", "missing_b", "excl"]
    )

    def row(name: str, s: dict[str, Any], cell: str) -> list[str]:
        return (
            [name, str(s["cells"]), _pct(s["pass_pct_all"])]
            + [_pct(s["pct_within"][t]) for t in th]
            + [
                _sci(s["median"]),
                _sci(s["max"]),
                cell,
                str(s["missing_in_a"]),
                str(s["missing_in_b"]),
                str(s["excluded"]),
            ]
        )

    rows = [head]
    for name, s in report.summary.items():
        rows.append(row(name, s, _cell(None, s["max_cell"])))
    o = report.overall
    rows.append(row("TOTAL", o, _cell(o["max_variable"], o["max_cell"])))
    widths = [max(len(r[i]) for r in rows) for i in range(len(head))]
    lines = [
        "  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip()
        for r in rows
    ]

    lines.append("")
    lines.append(f"reference: {report.reference}")
    lines.append(f"periods compared: {', '.join(report.periods_compared) or '-'}")
    if report.periods_only_in_a:
        lines.append(f"periods only in A: {', '.join(report.periods_only_in_a)}")
    if report.periods_only_in_b:
        lines.append(f"periods only in B: {', '.join(report.periods_only_in_b)}")
    lines.append(
        f"pass%: over pairs + unpaired cells (a missing cell never passes); "
        f"pairs only: {_pct(o['pass_pct'])}%"
    )
    for var, why in report.excluded.items():
        lines.append(f"excluded variable: {var}: {why}")
    for e in report.exclusions:
        where = ", ".join(f"{k}={v}" for k, v in e.where.items())
        lines.append(f"excluded cells: {e.variable} [{where}] {e.cells}: {e.why}")
    return "\n".join(lines)


@click.command("compare")
@click.argument("a", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.argument("b", type=click.Path(exists=True, dir_okay=False, path_type=Path))
@click.option(
    "--map",
    "map_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False, path_type=Path),
    help="YAML map (variables, dims, tolerances, exclusions).",
)
@click.option(
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    help="Write the JSON of the report here.",
)
@click.option(
    "--fail-below",
    type=click.FloatRange(0, 100),
    default=None,
    help="Exit with 1 if the % of cells that pass (unpaired ones count) is lower.",
)
@click.option(
    "--reference",
    type=click.Choice(["a", "b"]),
    default="b",
    show_default=True,
    help="Side in the denominator of d.",
)
@click.option(
    "--period-dim",
    type=int,
    default=None,
    help="Position of the period dimension in A and B (e.g. -1).",
)
@click.option(
    "--period",
    default=None,
    help="Fixed name of the period of A and B (solutions without periods).",
)
@click.option("--a-period-dim", type=int, default=None, help="--period-dim for A only.")
@click.option("--b-period-dim", type=int, default=None, help="--period-dim for B only.")
@click.option("--a-period", default=None, help="--period for A only.")
@click.option("--b-period", default=None, help="--period for B only.")
def compare_command(
    a: Path,
    b: Path,
    map_path: Path,
    out: Path | None,
    fail_below: float | None,
    reference: str,
    period_dim: int | None,
    period: str | None,
    a_period_dim: int | None,
    b_period_dim: int | None,
    a_period: str | None,
    b_period: str | None,
) -> None:
    """Compare the solutions A and B, in levels, cell by cell, as MAP says.

    The period of each source is given, never guessed: --period-dim or --period (for both
    sides) or --a-*/--b-* (for one side; it wins over the value for both).
    """

    def side_rule(pd: int | None, p: str | None) -> tuple[int | None, str | None]:
        if pd is not None or p is not None:
            return pd, p
        return period_dim, period

    try:
        mapping = Mapping.from_yaml(map_path)
        sol_a = _load_solution(
            a,
            *side_rule(a_period_dim, a_period),
            own_period=a_period_dim is not None or a_period is not None,
            variables=sorted({v.a.var for v in mapping.variables}),
            params=mapping.params("a"),
        )
        sol_b = _load_solution(
            b,
            *side_rule(b_period_dim, b_period),
            own_period=b_period_dim is not None or b_period is not None,
            variables=sorted({v.b.var for v in mapping.variables}),
            params=mapping.params("b"),
        )
        report = compare(sol_a, sol_b, mapping, reference=reference)
    except CompareError as exc:  # MappingError is a CompareError
        raise _CompareFailed(str(exc)) from exc

    click.echo(format_summary(report))
    if out is not None:
        report.to_json(out)
        click.echo(f"report: {out}")
    if fail_below is not None:
        got = report.overall["pass_pct_all"]
        if got is None or got < fail_below:
            click.echo(
                f"FAILED: {_pct(got)}% pass < --fail-below {fail_below:g}%", err=True
            )
            raise SystemExit(FAIL_BELOW_EXIT)
