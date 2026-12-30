"""The solve strategy of a MANAGE year on the family (JAX) backend.

MANAGE's rows can hold at more than one point, and a Newton solver that jumps a
whole year or a whole shock may end at one GAMS does not (negative use of
capital). Two places do it: the change from the first year to the second, and a
shock that takes the government from borrowing to not borrowing, where
``e_interest`` has a kink. ``by_continuation`` walks there instead: from last
year's solution, which solves the rows at last year's fixed cells, it moves
the fixed cells to this year's in steps, and then the shock's in steps. A step
that does not converge, or where a quantity or price changes sign
(``shocks.sign_flips``), is taken again at half its length.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from equilibria.core.recipe import Solver
from equilibria.templates.manage.steps import move_fixed

Cells = dict[str, dict[tuple, float]]
# a step is halved at most this many times before the year is given up
HALVINGS = 5


def _walk(
    model: Any, solver: Solver, t: str, prior: str, steps: int, start: Cells, end: Cells
) -> str:
    """Move the fixed cells of ``t`` from ``start`` to ``end`` in ``steps`` steps,
    each solved from the last one's solution; the last step sets ``end`` itself."""
    from equilibria.templates.manage.shocks import sign_flips

    names = model.var_names()
    done, length, shortest = 0.0, 1 / steps, 1 / steps / 2**HALVINGS
    while done < 1:
        to = 1.0 if done + length > 1 - 1e-9 else done + length
        kept = {n: model.values(n, t) for n in names}
        for n, cells in end.items():
            first = start[n]
            move_fixed(
                model,
                n,
                t,
                {
                    k: x if to == 1 else first[k] + to * (x - first[k])
                    for k, x in cells.items()
                },
            )
        status = solver(model)
        if status == "optimal":
            flips = sign_flips(model, prior, t)
            if not flips:
                done = to
                continue
            name, key, *_ = flips[0]
            status = f"{len(flips)} quantities or prices change sign, as {name}{key}"
        length /= 2
        if length < shortest:
            return status
        for n in names:
            model.set_values(n, t, kept[n])
    return "optimal"


def _moved(start: Mapping[str, Mapping], end: Mapping[str, Mapping]) -> Cells:
    """The cells of ``end`` whose value is not the one in ``start``."""
    out = {
        n: {k: x for k, x in cells.items() if x != start[n][k]}
        for n, cells in end.items()
    }
    return {n: cells for n, cells in out.items() if cells}


def by_continuation(
    year_steps: int = 2, shock_steps: int = 10
) -> Callable[[Any, Solver], str]:
    """The strategy: the year in ``year_steps`` steps, then the cells the shock
    moved in ``shock_steps``. The first year has no solved year before it: it is one
    solve from ``resLastYear.inc``'s start."""

    def strategy(model: Any, solver: Solver) -> str:
        from equilibria.solver.newton_family import _active_period
        from equilibria.templates.manage.shocks import shock_path

        t = _active_period(model)
        at = model.periods.index(t)
        prior = model.periods[at - 1]
        names = model.var_names()
        shock = shock_path(model, t)
        before = {
            n: {k: a for k, (a, _) in cells.items()} for n, cells in shock.items()
        }
        after = {n: {k: b for k, (_, b) in cells.items()} for n, cells in shock.items()}
        for n, cells in before.items():
            move_fixed(model, n, t, cells)
        if at == 1:
            status = solver(model)
        else:
            last = {n: model.values(n, prior) for n in names}
            goal = {}
            for n in names:
                now, held = model.values(n, t), model.fixed_cells(n, t)
                goal[n] = {k: now[k] for k in held}
                model.set_values(
                    n, t, {k: x for k, x in last[n].items() if k not in held}
                )
            status = _walk(
                model, solver, t, prior, year_steps, last, _moved(last, goal)
            )
        if status != "optimal":
            return f"{status} (the year)"
        if after:
            status = _walk(model, solver, t, prior, shock_steps, before, after)
            if status != "optimal":
                return f"{status} (the shock)"
        return "optimal"

    return strategy


__all__ = ["by_continuation"]
