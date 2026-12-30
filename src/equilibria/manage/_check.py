"""check_steps() of the manage door: the same exercise solved with shorter steps."""

from __future__ import annotations

import logging
from dataclasses import replace
from typing import Any

import pandas as pd

from equilibria.core.exercise import Exercise
from equilibria.core.recipe import Recipe
from equilibria.templates.manage.continuation import on_family

log = logging.getLogger(__name__)

# Two solves of one point differ by the solver's rounding, far below these. In the
# model's units: prices near 1, values with GDP = 1e5.
REL, FLOOR = 1e-4, 1e-6


def _finer(recipe: Recipe, times: int) -> Recipe:
    plans = {}
    for kind, plan in recipe.plans.items():
        if plan.solver is not None:
            finer = getattr(plan.strategy, "finer", None)
            if finer is None:
                raise ValueError(
                    f"the strategy of the {kind!r} periods has no shorter steps "
                    "(no finer(times)): check_steps cannot repeat them"
                )
            plan = replace(plan, strategy=finer(times))
        plans[kind] = plan
    return replace(recipe, plans=plans)


def check_steps(ex: Exercise, times: int = 2) -> pd.DataFrame:
    """Solve a run exercise again with steps ``times`` shorter and list the cells
    that moved: one row per cell, columns ``variable``, ``cell``, ``year``,
    ``first``, ``again`` and ``gap`` (relative), the largest gap first. Empty: both
    runs reach the same point.

    MANAGE's equations can hold at more than one point, and a false one can have
    every sign right, so ``results`` does not see it. A long step is what reaches
    it: a result that depends on the steps is not to be trusted, and it is logged
    as a WARNING. An empty table is evidence, not a proof.

    ``ex`` keeps its own run. Raises ``RuntimeError`` when either run did not
    solve, and ``ValueError`` when there are no steps to shorten (Pyomo solves a
    year with no shock at once; the family backend walks every year)."""
    if times < 2:
        raise ValueError(f"times must be at least 2, got {times}")
    ex.require_solved()
    model: Any = ex.model
    if not on_family(model) and not ex.recipe.has_kind("shock"):
        raise ValueError(
            "on Pyomo a year with no shock is one solve, with no steps to shorten; "
            'use MANAGE(..., backend="family")'
        )
    again = Exercise(ex.template, _finer(ex.recipe, times), ex.shock, ex.overwrite)
    again.run()
    try:
        again.require_solved()
    except RuntimeError as e:
        raise RuntimeError(
            f"the run with steps {times} times shorter did not solve, so there is "
            f"nothing to compare: {e}"
        ) from e
    finer: Any = again.model
    rows = []
    for name in model.var_names():
        for year in model.periods:
            other = finer.values(name, year)
            for key, a in model.values(name, year).items():
                b = other[key]
                gap = abs(a - b)
                if gap > max(FLOOR, REL * max(abs(a), abs(b))):
                    rel = gap / max(abs(a), abs(b))
                    rows.append((name, "/".join(key), year, a, b, rel))
    out = pd.DataFrame(
        rows, columns=["variable", "cell", "year", "first", "again", "gap"]
    ).sort_values("gap", ascending=False, ignore_index=True)
    if len(out):
        w = out.iloc[0]
        log.warning(
            "%d cells change when the steps are %d times shorter (%s(%s) in %s: "
            "%.6g -> %.6g): the equations hold at more than one point; raise "
            "Shock.steps until the result stops changing",
            len(out), times, w["variable"], w["cell"], w["year"], w["first"], w["again"],
        )  # fmt: skip
    else:
        log.info("same solution with steps %d times shorter", times)
    return out
