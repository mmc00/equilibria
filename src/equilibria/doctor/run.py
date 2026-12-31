"""Whether a run's periods are answers, from what the run measured as it solved.

The run already fails a period whose Walras gap is not zero
(``core.run_check.RunCheck``); here the same measurements are listed with what to do.
Nothing is measured again: an earlier period's equations are off by the time the run
ends.
"""

from __future__ import annotations

from typing import Any

from equilibria.core.driver import NOT_SOLVED
from equilibria.core.run_check import ROW_TOL, RunCheck
from equilibria.doctor.dependencies import MISSING, OK, WARN, Check
from equilibria.doctor.table import print_checks


def check_run(exercise: Any) -> list[Check]:
    """The checks of each period ``exercise`` solved, named ``"<period>: <check>"``. A
    model that measures nothing at its solved points only gets the solver's check."""
    if exercise.codes is None:
        raise RuntimeError("run the exercise first: ex.run()")
    measured = getattr(exercise.model, "run_checks", {})
    out: list[Check] = []
    for period, result in exercise.codes.items():
        code = result["code"]
        if code == NOT_SOLVED:
            continue
        found = measured.get(period)
        # a point is only measured once the solver said "optimal"
        if found is None and code != "optimal":
            out.append(
                Check(
                    f"{period}: solver",
                    MISSING,
                    f"ended with {code!r}",
                    result.get("why")
                    or "try a smaller shock, or gtap_static(shock_steps=...)",
                )
            )
            continue
        out.append(Check(f"{period}: solver", OK, "optimal"))
        if found is not None:
            out += _point(found)
    return out


def _point(c: RunCheck) -> list[Check]:
    if c.gap is None:
        walras = Check(f"{c.period}: walras", WARN, "not measured")
    elif c.balanced:
        walras = Check(f"{c.period}: walras", OK, f"{c.gap:.1e}")
    else:
        walras = Check(
            f"{c.period}: walras",
            MISSING,
            f"{c.gap:.1e}, should be 0: do not use these results",
            "solve it again on the other backend (backend='family' or 'pyomo' in the "
            "template) and compare; the equation and the floors below say where to look",
        )
    if not c.worst_residual <= ROW_TOL:
        rows = Check(
            f"{c.period}: equations",
            MISSING if c.every_row else WARN,
            f"{c.worst_row or 'the worst one'} is off by {c.worst_residual:.1e}",
        )
    else:
        rows = Check(
            f"{c.period}: equations", OK, f"all hold within {c.worst_residual:.1e}"
        )
    if c.on_floor:
        floors = Check(
            f"{c.period}: floors",
            WARN,
            _first(c.on_floor),
            "a floor only keeps the solver away from zero: a price there is not a "
            "result; try a smaller shock",
        )
    else:
        floors = Check(f"{c.period}: floors", OK, "no variable on its floor")
    if c.sign_changes is None:
        return [walras, rows, floors]
    if c.sign_changes:
        signs = Check(
            f"{c.period}: signs",
            WARN,
            f"{len(c.sign_changes)} quantities or prices changed sign from the year "
            f"before: {_first(c.sign_changes)}",
            "the equations can hold at a point with negative quantities, which is not "
            "a result: apply the shock in more steps",
        )
    else:
        signs = Check(f"{c.period}: signs", OK, "no quantity or price changed sign")
    return [walras, rows, floors, signs]


def _first(cells: tuple[str, ...], n: int = 5) -> str:
    more = f" and {len(cells) - n} more" if len(cells) > n else ""
    return ", ".join(cells[:n]) + more


def diagnose(exercise: Any) -> list[Check]:
    """Print ``check_run(exercise)`` as a table and return it."""
    checks = check_run(exercise)
    print_checks(checks, heading=">_ equilibria doctor  ::  run", bad="FAILED")
    return checks
