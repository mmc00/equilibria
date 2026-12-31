#!/usr/bin/env python
"""Generic equilibria parity-debug CLI: locate → isolate → trace → check-warmstart → check-solution.

Usage:
  triage.py --list
  triage.py --dataset D --scenario S [--top N]              variables that differ
  triage.py --dataset D --scenario S --inspect VAR          the worst cell of VAR
  triage.py --dataset D --scenario S --trace [--cell K1,K2] rows, largest residual first
  triage.py --dataset D --scenario S --check-warmstart
  triage.py --dataset D --scenario S --check-solution

The case is solved from Python's own calibration, never from the reference. The
reference is the recorded run of the case under data/, or --gdx-ref. --backend family
runs it on JAX (no altertax and no residuals there; the only way for 15x10 and 20x41).

--check-warmstart reports, at the point the solver receives and without solving, the
equations with large residuals and the variables far from the GAMS level.

--check-solution reports the equations with a residual over the tolerance after the
solve: a row the solver could not move (its paired variable has a zero Jacobian
column, stuck at a bound), which no value, closure or .nl comparison shows.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "parity"))

from _adapter_protocol import AdapterRegistry  # noqa: E402
from _triage_steps import (  # noqa: E402
    compare,
    step_isolate,
    step_locate,
    step_residuals,
)


def cmd_list(backend: str) -> int:
    for template in AdapterRegistry.list_templates():
        print(f"{template}:")
        for ds, sc in AdapterRegistry.get(template)(backend).enumerate_combinations():
            print(f"  {ds}/{sc}")
    return 0


def _print_rows(rows: list[tuple[float, str, tuple]], none: str) -> None:
    if not rows:
        print(f"  {none}")
    for resid, name, idx in rows:
        print(f"  {name:<30s} idx={idx!s:<40s} resid={resid:.3e}")


def _print_variables(rows: list[dict]) -> None:
    print(
        f"  {'gams_var':<14s} {'py_var':<14s} {'cells':>7s} {'diverge':>8s} "
        f"{'missing':>8s} {'max_rel':>10s}  worst_key"
    )
    for r in rows:
        print(
            f"  {r['gams_var']:<14s} {r['py_var']:<14s} {r['cells']:>7d} "
            f"{r['diverge']:>8d} {r['missing']:>8d} {r['max_rel_err']:>9.2%}  "
            f"{r['worst']['key']}"
        )


def cmd_run(args: argparse.Namespace) -> int:
    try:
        adapter = AdapterRegistry.get(args.template)(args.backend)
    except KeyError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    case = (args.dataset, args.scenario)
    if case not in adapter.enumerate_combinations():
        known = adapter.enumerate_combinations()
        print(f"error: {case} not in {known}", file=sys.stderr)
        return 2

    if args.check_warmstart:
        point = adapter.start_point(*case)
        print(f"{'/'.join(case)}: the start point of '{point.period}', not solved")
    else:
        point = adapter.solved_point(*case)
        print(f"{'/'.join(case)}: '{point.period}' solved, {point.code}")

    if args.check_solution:
        print(f"\nEquations with residual > {args.tol_abs:.0e} at the solution:")
        rows = step_residuals(point.rows(), args.top, args.tol_abs)
        _print_rows(rows, "none: every active equation holds")
        return 0
    if args.trace:
        cell = tuple(args.cell.split(",")) if args.cell else ()
        print(f"\nLargest residuals, equations at {cell or 'every cell'}:")
        rows = step_residuals(point.rows(), args.top, cell=cell)
        _print_rows(rows, "no equation at that cell")
        return 0
    if args.check_warmstart and point.residuals is not None:
        print("\nEquation residuals at the start point:")
        rows = step_residuals(point.rows(), args.top, args.tol_abs)
        _print_rows(rows, "none: the start point holds every equation")

    gdx = Path(args.gdx_ref) if args.gdx_ref else adapter.reference_gdx(*case)
    print(f"\nreference: {gdx}")
    reference = adapter.load_reference(gdx, *case)
    left_out = adapter.unsolved(*case)
    rows, absent = compare(
        adapter.lookup(point),
        reference,
        args.tol_rel,
        args.tol_abs,
        # asked for by name, a variable the run does not solve is shown anyway
        skip=() if args.inspect else left_out,
    )
    if args.inspect:
        row = step_isolate(rows, args.inspect)
        if row is None:
            why = (
                "Python has no such variable"
                if args.inspect in absent
                else ("GAMS wrote no such variable in this period")
            )
            print(f"error: {args.inspect}: {why}", file=sys.stderr)
            return 2
        if args.inspect.lower() in left_out:
            print(f"  note: this run does not solve {args.inspect} (welfare)")
        print(f"  {row['match']}/{row['cells']} cells match, {row['missing']} missing")
        if row["worst"]:
            w = row["worst"]
            print(
                f"  key={w['key']}  py={w['py_val']:+.6e}  gams={w['gams_val']:+.6e}"
                f"  rel={row['max_rel_err']:.3%}"
            )
        return 0

    cells = sum(r["cells"] - r["missing"] for r in rows)
    match = sum(r["match"] for r in rows)
    print(f"{match}/{cells} cells match; variables that differ (top {args.top}):")
    found = step_locate(rows, args.top)
    if found:
        _print_variables(found)
    else:
        print("  none")
    if left_out:
        print(f"not solved by this run, left out: {', '.join(sorted(left_out))}")
    if absent:
        print(f"GAMS variables Python does not have: {', '.join(absent)}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--list", action="store_true", help="List the known cases.")
    ap.add_argument("--template", default="gtap")
    ap.add_argument("--dataset", help="e.g. gtap7_3x3, 9x10, nus333")
    ap.add_argument("--scenario", help="e.g. altertax_shock, gtap_shock, shock_tm10")
    ap.add_argument("--backend", default="pyomo", choices=("pyomo", "family"))
    ap.add_argument("--gdx-ref", help="GAMS GDX (default: the case's run in data/)")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--tol-rel", type=float, default=1e-3)
    ap.add_argument("--tol-abs", type=float, default=1e-6)
    ap.add_argument("--cell", help="With --trace: index elements, comma separated.")
    step = ap.add_mutually_exclusive_group()
    step.add_argument("--inspect", metavar="VAR", help="Worst cell of this variable.")
    step.add_argument("--trace", action="store_true", help="Largest residuals.")
    step.add_argument("--check-warmstart", action="store_true")
    step.add_argument("--check-solution", action="store_true")
    args = ap.parse_args()

    if args.list:
        return cmd_list(args.backend)
    missing = [k for k in ("dataset", "scenario") if getattr(args, k) is None]
    if missing:
        ap.error(f"missing required arguments: {missing}")
    return cmd_run(args)


if __name__ == "__main__":
    sys.exit(main())
