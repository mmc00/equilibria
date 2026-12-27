"""Report: the result of :func:`compare`, and how to export it.

Everything that is not compared is declared: unpaired cells (``unmatched``), excluded
variables with the reason (``excluded``), cells excluded by the map (``exclusions`` with the
reason and the count, ``excluded_cells`` one by one) and periods that only one side has
(``periods_only_in_a``/``_b``). An excluded cell is not measured: it counts neither as one
that passes nor as an unpaired one.
"""

from __future__ import annotations

import csv
import io
import json
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from equilibria.compare.align import align, common_periods
from equilibria.compare.errors import CompareError
from equilibria.compare.mapping import Mapping
from equilibria.compare.measure import rel_diff, summarize
from equilibria.compare.solution import Index, Solution


@dataclass(frozen=True)
class Cell:
    """One compared pair. ``index`` in the order of the dims of A, with the common names."""

    variable: str
    period: str
    index: Index
    a: float
    b: float
    d: float
    passed: bool


@dataclass(frozen=True)
class Unmatched:
    """A cell that one side has and the other does not (``missing_in``)."""

    variable: str
    period: str
    index: Index
    missing_in: str


@dataclass(frozen=True)
class Exclusion:
    """A cell exclusion of the map and how many cells it took out (``cells``).

    A cell that meets several exclusions counts in the first one declared.
    """

    variable: str
    where: dict[str, list[str]]  # with "period" if the exclusion limits it
    why: str
    cells: int


@dataclass(frozen=True)
class ExcludedCell:
    """An excluded cell; ``a``/``b`` are ``None`` if that side does not have it."""

    variable: str
    period: str
    index: Index
    a: float | None
    b: float | None
    why: str


@dataclass(frozen=True)
class Report:
    reference: str
    thresholds: tuple[float, ...]
    cells: list[Cell]
    unmatched: list[Unmatched]
    summary: dict[str, dict[str, Any]]
    overall: dict[str, Any]
    excluded: dict[str, str]
    periods_compared: list[str]
    periods_only_in_a: list[str]
    periods_only_in_b: list[str]
    exclusions: list[Exclusion]
    excluded_cells: list[ExcludedCell]

    def to_dict(self) -> dict[str, Any]:
        def fix(s: dict[str, Any]) -> dict[str, Any]:
            s = dict(s)
            s["pct_within"] = {repr(t): v for t, v in s["pct_within"].items()}
            if s.get("max_cell") is not None:
                period, index = s["max_cell"]
                s["max_cell"] = {"period": period, "index": list(index)}
            return s

        return {
            "reference": self.reference,
            "thresholds": list(self.thresholds),
            "periods_compared": self.periods_compared,
            "periods_only_in_a": self.periods_only_in_a,
            "periods_only_in_b": self.periods_only_in_b,
            "overall": fix(self.overall),
            "summary": {k: fix(v) for k, v in self.summary.items()},
            "excluded": [{"var": k, "why": v} for k, v in self.excluded.items()],
            "exclusions": [
                {"var": e.variable, "where": e.where, "why": e.why, "cells": e.cells}
                for e in self.exclusions
            ],
            "excluded_cells": [
                {
                    "variable": x.variable,
                    "period": x.period,
                    "index": list(x.index),
                    "a": x.a,
                    "b": x.b,
                    "why": x.why,
                }
                for x in self.excluded_cells
            ],
            "unmatched": [
                {
                    "variable": u.variable,
                    "period": u.period,
                    "index": list(u.index),
                    "missing_in": u.missing_in,
                }
                for u in self.unmatched
            ],
            "cells": [
                {
                    "variable": c.variable,
                    "period": c.period,
                    "index": list(c.index),
                    "a": c.a,
                    "b": c.b,
                    "d": c.d,
                    "passed": c.passed,
                }
                for c in self.cells
            ],
        }

    def to_json(self, path: str | Path | None = None, *, indent: int | None = 2) -> str:
        """The report as JSON; with ``path``, it is also written there."""
        text = json.dumps(self.to_dict(), indent=indent)
        if path is not None:
            Path(path).write_text(text)
        return text

    def to_csv(self, path: str | Path | None = None) -> str:
        """The report as CSV, one row per cell; with ``path``, it is also written there.

        Columns ``variable, period, index, a, b, d, status``. ``index`` joins the elements with
        ``"."`` (as GAMS: ``USA.Food``). ``status`` is ``pass``, ``fail``, ``missing_in_a``,
        ``missing_in_b`` or ``excluded``; an unpaired cell leaves ``a``, ``b`` and ``d`` empty; an
        excluded one leaves ``d`` empty (it is not measured), and ``a``/``b`` empty if that side
        does not have it. First the pairs, then the unpaired cells, then the excluded ones.
        """
        buf = io.StringIO()
        w = csv.writer(buf, lineterminator="\n")
        w.writerow(["variable", "period", "index", "a", "b", "d", "status"])
        for c in self.cells:
            status = "pass" if c.passed else "fail"
            w.writerow([c.variable, c.period, ".".join(c.index), c.a, c.b, c.d, status])
        for u in self.unmatched:
            w.writerow(
                [
                    u.variable,
                    u.period,
                    ".".join(u.index),
                    "",
                    "",
                    "",
                    f"missing_in_{u.missing_in}",
                ]
            )
        for x in self.excluded_cells:
            w.writerow(
                [
                    x.variable,
                    x.period,
                    ".".join(x.index),
                    "" if x.a is None else x.a,
                    "" if x.b is None else x.b,
                    "",
                    "excluded",
                ]
            )
        text = buf.getvalue()
        if path is not None:
            Path(path).write_text(text)
        return text


def _pass_pct_all(s: dict[str, Any]) -> float | None:
    """% of cells that pass over pairs + unpaired (a missing cell never passes); ``None`` if
    there are none. The excluded ones do not count.
    """
    total = s["cells"] + s["missing_in_a"] + s["missing_in_b"]
    return None if total == 0 else 100.0 * s["passed"] / total


def compare(a: Solution, b: Solution, mapping: Mapping, reference: str = "b") -> Report:
    """Compares ``a`` and ``b`` in levels, cell by cell, as ``mapping`` says.

    ``reference`` is the side in the denominator of ``d = |A-B| / max(|ref|, abs_floor)``.
    Only the periods (already renamed) that both sides have are compared. The cells that meet
    a cell exclusion of the map (``where``) are not measured: they go to
    ``Report.excluded_cells`` and their count to ``Report.exclusions``.
    """
    if reference not in ("a", "b"):
        raise CompareError(f"reference must be 'a' or 'b', not {reference!r}")
    # A variable with no level in a source (GEMPACK, NOLV) is not compared: it is
    # excluded and declared with the reason, never left out in silence.
    no_level: dict[str, str] = {}
    for vm in mapping.variables:
        for side, sol in (("a", a), ("b", b)):
            why = sol.no_level.get(vm.side(side).var)
            if why is not None and vm.name not in no_level:
                no_level[vm.name] = f"{side}: {vm.side(side).var} {why}"
    if no_level:
        mapping = replace(
            mapping,
            variables=tuple(v for v in mapping.variables if v.name not in no_level),
            cell_exclusions=tuple(
                ce for ce in mapping.cell_exclusions if ce.variable not in no_level
            ),
        )
    th = mapping.thresholds
    common, only_a, only_b = common_periods(a, b, mapping)
    cells: list[Cell] = []
    unmatched: list[Unmatched] = []
    summary: dict[str, dict[str, Any]] = {}
    counts = {id(ce): 0 for ce in mapping.cell_exclusions}
    excluded_cells: list[ExcludedCell] = []
    for al in align(a, b, mapping, set(common)):
        vm = al.var
        n_excluded_before = len(excluded_cells)
        mine_excl = [ce for ce in mapping.cell_exclusions if ce.variable == vm.name]

        def excluded(
            key: tuple[str, Index], va: float | None, vb: float | None
        ) -> bool:
            ce = next((c for c in mine_excl if c.matches(vm.a.dims, *key)), None)
            if ce is None:
                return False
            counts[id(ce)] += 1
            excluded_cells.append(ExcludedCell(vm.name, *key, va, vb, ce.why))
            return True

        mine = []
        for (period, index), va, vb in al.pairs:
            if excluded((period, index), va, vb):
                continue
            d = rel_diff(va, vb, vb if reference == "b" else va, vm.tol.abs_floor)
            mine.append(Cell(vm.name, period, index, va, vb, d, d <= vm.tol.rel))
        cells.extend(mine)
        miss_b = [k for k, v in al.missing_in_b.items() if not excluded(k, v, None)]
        miss_a = [k for k, v in al.missing_in_a.items() if not excluded(k, None, v)]
        unmatched += [Unmatched(vm.name, p, i, "b") for p, i in miss_b]
        unmatched += [Unmatched(vm.name, p, i, "a") for p, i in miss_a]
        s = summarize(
            [c.d for c in mine],
            [c.passed for c in mine],
            [(c.period, c.index) for c in mine],
            th,
        )
        s["missing_in_a"] = len(miss_a)
        s["missing_in_b"] = len(miss_b)
        s["pass_pct_all"] = _pass_pct_all(s)
        s["excluded"] = len(excluded_cells) - n_excluded_before
        s["tol"] = {"rel": vm.tol.rel, "abs_floor": vm.tol.abs_floor}
        s["divide_by"] = {
            side: [sc.describe() for sc in vm.side(side).divide_by]
            for side in ("a", "b")
        }
        summary[vm.name] = s
    overall = summarize(
        [c.d for c in cells],
        [c.passed for c in cells],
        [(c.variable, c.period, c.index) for c in cells],
        th,
    )
    mc = overall.pop("max_cell")
    overall["max_variable"] = None if mc is None else mc[0]
    overall["max_cell"] = None if mc is None else mc[1:]
    overall["missing_in_a"] = sum(u.missing_in == "a" for u in unmatched)
    overall["missing_in_b"] = sum(u.missing_in == "b" for u in unmatched)
    overall["excluded"] = len(excluded_cells)
    overall["pass_pct_all"] = _pass_pct_all(overall)
    exclusions = [
        Exclusion(
            ce.variable,
            {d: sorted(e) for d, e in ce.where.items()}
            | ({} if ce.periods is None else {"period": sorted(ce.periods)}),
            ce.why,
            counts[id(ce)],
        )
        for ce in mapping.cell_exclusions
    ]
    return Report(
        reference,
        th,
        cells,
        unmatched,
        summary,
        overall,
        dict(mapping.excluded) | no_level,
        common,
        only_a,
        only_b,
        exclusions,
        excluded_cells,
    )
