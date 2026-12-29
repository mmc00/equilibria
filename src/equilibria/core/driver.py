"""The driver (ADR-0011): flies a recipe over a model with periods.

For each period of the recipe: the steps before, the solve with the period's
strategy and solver, the residual, the steps after. It knows no model, no shock
and no closure, and keeps no state between runs.
"""

from __future__ import annotations

import logging
import math
import time
import warnings
from collections.abc import Mapping
from typing import Any

from equilibria.core import camera as _camera
from equilibria.core import time_cap
from equilibria.core.period_model import PeriodModel
from equilibria.core.recipe import KindPlan, Recipe, StepContext

NOT_SOLVED = "not solved"

_log = logging.getLogger(__name__)


def _solve(model: PeriodModel, plan: KindPlan, period: str) -> str:
    """The period's status; an exception from the solver becomes an
    ``"error: <Type>: <message>"`` status, logged, so later periods still run.
    The Pyomo time cap (``PyomoTimeCapExceeded``, a ``BaseException``) is not
    caught: it stops the run (ADR-0014)."""
    if not plan.solver:
        return NOT_SOLVED
    try:
        return plan.strategy(model, plan.solver)
    except Exception as exc:  # reported in the results, never swallowed
        _log.warning("period %s: the solve raised %r", period, exc)
        return f"error: {type(exc).__name__}: {exc}"


def _residual(model: PeriodModel, period: str) -> float:
    """The period's residual; ``nan`` when the rows cannot be evaluated
    (e.g. a division by zero at the point the solve left)."""
    t0 = time.perf_counter()
    try:
        r = model.residual(period)
    except (ArithmeticError, ValueError) as exc:
        _log.warning("period %s: residual not evaluable: %r", period, exc)
        return math.nan
    _log.info("period %s: residual %.3g (%.1f s)", period, r, time.perf_counter() - t0)
    return r


def fly(
    model: PeriodModel,
    recipe: Recipe,
    *,
    template: Any = None,
    shock: Mapping[str, Any] | None = None,
    camera: _camera.Camera | None = None,
) -> dict[str, dict[str, Any]]:
    """Run every period of ``recipe`` on ``model`` (a ``PeriodModel``).

    Returns ``{period: {"code": status, "residual": largest row residual}}``, with
    ``"why"`` in words for a period that did not solve, when the model can tell.
    A period whose solve fails, or raises, is reported and the next one still
    runs. Exceptions from the steps are not caught: they are bugs, not results.

    ``camera`` (``core.camera``) is shot at each period's points and, if this is
    the outermost run, at ``"final"``; ``None`` keeps the camera already held.
    """
    with _camera.active(camera), _camera.flying() as level:
        codes = {
            period.name: fly_period(
                model, recipe, period.name, template=template, shock=shock
            )
            for period in recipe.periods
        }
        if level == 1:
            _camera.shoot("final", model, None)
    return codes


def fly_period(
    model: PeriodModel,
    recipe: Recipe,
    period: str,
    *,
    template: Any = None,
    shock: Mapping[str, Any] | None = None,
    camera: _camera.Camera | None = None,
) -> dict[str, Any]:
    """Run one period of ``recipe`` on ``model``, as :func:`fly` runs it (its steps
    before, the solve, the residual, its steps after); returns its
    ``{"code", "residual"}``. Flying the periods one by one in the recipe's order
    is :func:`fly`; a caller may look at the model between them."""
    with _camera.active(camera):
        return _fly_period(model, recipe, period, template=template, shock=shock)


def _fly_period(
    model: PeriodModel,
    recipe: Recipe,
    period: str,
    *,
    template: Any,
    shock: Mapping[str, Any] | None,
) -> dict[str, Any]:
    by_name = {p.name: p for p in recipe.periods}
    if period not in by_name:
        raise ValueError(
            f"no period {period!r} in the recipe (periods: {', '.join(by_name)})"
        )
    p = by_name[period]
    plan = recipe.plan(p)
    ctx = StepContext(
        model=model,
        template=template,
        recipe=recipe,
        period=p,
        prior=recipe.prior(p),
        shock=dict(shock or {}),
    )
    from equilibria.family.phases import (
        phase,  # timing only (records nothing off a run)
    )

    def timed(step: Any) -> None:
        name = getattr(step, "__qualname__", None) or type(step).__name__
        with phase(f"{p.name}.step.{name}"):
            step(ctx)

    # The Pyomo time cap is checked between steps and around the solve; the
    # solvers check it inside (ADR-0014). Without an open clock (the family
    # backend, or no exercise) each check is a no-op.
    _camera.shoot("start", model, p.name)
    for step in plan.before:
        time_cap.check(f"period {p.name}, before {_name(step)}")
        timed(step)
    _camera.shoot("prepared", model, p.name)
    time_cap.check(f"period {p.name}, before the solve")
    code = _solve(model, plan, p.name)
    time_cap.check(f"period {p.name}, after the solve")
    residual = _residual(model, p.name)
    _camera.shoot("solved", model, p.name)
    ctx.status = code
    if code == "optimal" and plan.check is not None:
        problem = plan.check(ctx)
        if problem is not None:
            _log.warning("period %s: the solver said optimal, but %s", p.name, problem)
            ctx.status = code = problem
    why = ""
    if code not in ("optimal", NOT_SOLVED):
        ask = getattr(model, "why_not_solved", None)
        why = ask(p.name) if ask is not None else ""
    for step in plan.after:
        time_cap.check(f"period {p.name}, before {_name(step)}")
        timed(step)
    out = {"code": code, "residual": residual}
    if why:
        _log.warning("period %s did not solve. %s", p.name, why)
        warnings.warn(f"period {p.name} did not solve. {why}", stacklevel=2)
        out["why"] = why
    return out


def _name(step: Any) -> str:
    return getattr(step, "__name__", None) or type(step).__name__
