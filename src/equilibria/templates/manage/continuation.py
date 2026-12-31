"""How a MANAGE year is solved: by steps, on the family (JAX) backend.

MANAGE's rows can hold at more than one point, and a Newton solver that jumps a
whole year or a whole shock may end at one GAMS does not (negative use of
capital). Two places do it: the change from the first year to the second, and a
shock that takes the government from borrowing to not borrowing, where
``e_interest`` has a kink. ``Continuation`` walks there instead: from last
year's solution, which solves the rows at last year's fixed cells, it moves
the fixed cells to this year's in steps, and then the shock's in steps. A step
that does not converge, or where a quantity or price changes sign
(``shocks.sign_flips``), is taken again at half its length.

``BackendStrategy`` is the recipes' default: this walk on the family backend, the
shock's own steps (``shocks.stepped``) on Pyomo. ``finer(times)`` of a strategy is
the same one with shorter steps, to check a solution (``equilibria.manage.check_steps``).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any

from equilibria.core.recipe import Solver, solve_once
from equilibria.templates.manage.steps import move_fixed

Cells = dict[str, dict[tuple, float]]
# a step is halved at most this many times before the year is given up
HALVINGS = 5
# and from last year's solution when the baseline's is there to start from instead
HALVINGS_WITH_BASELINE = 1
# the year whose start point is already its solution before the shock
# (``shocks.start_from_baseline``), kept on the model
SOLVED_START = "manage_solved_start"
# the solved model of the policy's own baseline, kept on the model
BASELINE = "manage_baseline"


def _walk(
    model: Any,
    solver: Solver,
    t: str,
    prior: str,
    steps: int,
    start: Cells,
    end: Cells,
    halvings: int = HALVINGS,
) -> str:
    """Move the fixed cells of ``t`` from ``start`` to ``end`` in ``steps`` steps,
    each solved from the last one's solution; the last step sets ``end`` itself."""
    from equilibria.templates.manage.shocks import sign_flips

    names = model.var_names()
    done, length, shortest = 0.0, 1 / steps, 1 / steps / 2**halvings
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


def _from_baseline(
    model: Any,
    solver: Solver,
    t: str,
    prior: str,
    steps: int,
    goal: Cells,
    baseline: Any,
) -> str:
    """Walk to the year from the baseline's solution of the same year, which solves
    the rows at the baseline's fixed cells. Last year's is on the other side of the
    kink of ``e_interest`` when the year itself takes the government from not
    borrowing to borrowing, as 2020 does in Costa Rica with a higher VAT."""
    there = set(baseline.var_names())
    start: Cells = {}
    for n, cells in goal.items():
        level = baseline.values(n, t) if n in there else {}
        model.set_values(n, t, {k: x for k, x in level.items() if k not in cells})
        start[n] = {k: level.get(k, x) for k, x in cells.items()}
    for n, cells in start.items():
        move_fixed(model, n, t, cells)
    return _walk(model, solver, t, prior, steps, start, _moved(start, goal))


@dataclass(frozen=True)
class Continuation:
    """The strategy: the year in ``year_steps`` steps, then the cells the shock
    moved in ``shock_steps``. The first year has no solved year before it: it is one
    solve from ``resLastYear.inc``'s start. So is a year that starts from the
    baseline's solution (``SOLVED_START``). A later year that cannot be reached from
    last year is walked to from the baseline's solution of it, in a policy that has
    its baseline (``BASELINE``)."""

    year_steps: int = 2
    shock_steps: int = 10

    def __call__(self, model: Any, solver: Solver) -> str:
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
        if at == 1 or getattr(model, SOLVED_START, None) == t:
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
            baseline = getattr(model, BASELINE, None)
            halvings = HALVINGS if baseline is None else HALVINGS_WITH_BASELINE
            moved = _moved(last, goal)
            status = _walk(
                model, solver, t, prior, self.year_steps, last, moved, halvings
            )
            if status != "optimal" and baseline is not None:
                status = _from_baseline(
                    model, solver, t, prior, self.year_steps, goal, baseline
                )
        if status != "optimal":
            return f"{status} (the year)"
        if after:
            status = _walk(model, solver, t, prior, self.shock_steps, before, after)
            if status != "optimal":
                return f"{status} (the shock)"
        return "optimal"

    def finer(self, times: int) -> Continuation:
        """The same walk with steps ``times`` shorter."""
        return Continuation(self.year_steps * times, self.shock_steps * times)


@dataclass(frozen=True)
class BackendStrategy:
    """The default strategy of a year. On the family backend, ``Continuation``; the
    shock takes at least ``steps`` steps. On Pyomo, the shock in ``steps`` steps,
    or one solve in a year with no shock (``steps=None``)."""

    steps: int | None = None
    times: int = 1

    def __call__(self, model: Any, solver: Solver) -> str:
        from equilibria.templates.manage.shocks import stepped

        if on_family(model):
            usual = Continuation()
            walk = replace(usual, shock_steps=max(usual.shock_steps, self.steps or 1))
            return walk.finer(self.times)(model, solver)
        if self.steps is None:
            return solve_once(model, solver)
        return stepped(self.steps * self.times)(model, solver)

    def finer(self, times: int) -> BackendStrategy:
        return replace(self, times=self.times * times)


def on_family(model: Any) -> bool:
    """Whether ``model`` is a family (JAX) build: it brings its own solver."""
    return getattr(model, "year_solver", None) is not None


def backend_solver(model: Any) -> str:
    """The default solver of a year: the family model's own, else IPOPT."""
    from equilibria.solver.ipopt import ipopt

    return (model.year_solver if on_family(model) else ipopt())(model)


__all__ = ["BackendStrategy", "Continuation", "backend_solver", "on_family"]
