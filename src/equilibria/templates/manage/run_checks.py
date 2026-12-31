"""What is measured in every year MANAGE solves, on either backend.

``check_year`` is the ``check`` of the recipes' solved years. It keeps a ``RunCheck`` per
year on ``model.run_checks``, which ``equilibria.doctor.check_run`` reads, and fails a
year where an equation does not hold or the Walras gap is not zero: MANAGE solves a square
system of equations, so no row may stay unmet.
"""

from __future__ import annotations

from typing import Any, cast

from equilibria.core.recipe import StepContext
from equilibria.core.run_check import RunCheck

WALRAS_ROW = "e_walras"


def walras_gap(model: Any, period: str) -> float:
    """The gap ``e_walras`` defines, read from the row and not from the variable: at a
    point no solve reached, the variable still says last year's 0. The row is
    ``walras == gap``, so with ``walras`` at 0 its distance is the gap."""
    level = model.value("walras", (), period)
    model.set_value("walras", (), period, 0.0)
    try:
        return model.worst_row(period, only=_walras_names(model))[1]
    finally:
        model.set_value("walras", (), period, level)


def _walras_names(model: Any) -> frozenset[str]:
    """The Pyomo backend names an equation's component ``<name>_con``."""
    names = frozenset({WALRAS_ROW, f"{WALRAS_ROW}_con"}) & set(model.row_names())
    if not names:
        raise KeyError(f"no equation {WALRAS_ROW!r} in the model")
    return names


def check_year(ctx: StepContext) -> str | None:
    """Measure the solved year and return why it is not an answer. A change of
    sign is only kept: ``results`` logs it."""
    from equilibria.templates.manage.shocks import sign_flips

    m = cast("Any", ctx.model)
    year = ctx.period.name
    row, off = m.worst_row(year)
    flips = sign_flips(m, ctx.prior.name, year) if ctx.prior is not None else []
    found = RunCheck(
        year,
        gap=walras_gap(m, year),
        income=m.value("gdpmp", (), year),
        worst_row=row,
        worst_residual=off,
        sign_changes=tuple(f"{name}[{','.join(key)}]" for name, key, *_ in flips),
        every_row=True,
    )
    if getattr(m, "run_checks", None) is None:
        m.run_checks = {}
    m.run_checks[year] = found
    return found.problem


__all__ = ["check_year", "walras_gap"]
