"""MANAGE's recipe: the one-year run, 2014 calibrated, 2015 solved (design,
"Recipe manage_one_year").

GAMS loops over ``ts = {2015}`` only (``run.gms:112``): 2014 is the calibrated
base, never solved, and its residual is the calibration identity. The periods
are named after the GDX year labels, so the comparison reads them directly.
"""

from __future__ import annotations

from equilibria.core.recipe import (
    KindPlan,
    Period,
    Recipe,
    Solver,
    Strategy,
)
from equilibria.core.steps import freeze_other_periods
from equilibria.templates.manage.continuation import BackendStrategy, backend_solver
from equilibria.templates.manage.data import BASE_YEAR
from equilibria.templates.manage.run_checks import check_year
from equilibria.templates.manage.steps import (
    advance_year,
    positive_rate,
    start_emission_tax,
    start_from_last_year,
    unread_from_last_year,
)


def manage_years(
    last: str | int, solver: Solver | None = None, strategy: Strategy | None = None
) -> Recipe:
    """``2014`` (calibrate, no solve), then one step per year up to ``last``: the
    exogenous cells and the lags moved to the year, the start point built as
    ``resLastYear.inc`` builds it (the free cells, then those no row reads, which
    GAMS reports at that level), then the solve. The data must have the years
    (``MANAGEData.years``). With no ``solver`` or ``strategy``, each is the one of the
    model's backend (``continuation``)."""
    base = int(BASE_YEAR)
    if int(last) <= base:
        raise ValueError(f"last = {last}: a year after {base} expected")
    return Recipe(
        periods=(
            Period(BASE_YEAR, "calibrate"),
            *(Period(str(y), "step") for y in range(base + 1, int(last) + 1)),
        ),
        plans={
            "calibrate": KindPlan(before=(freeze_other_periods,)),
            "step": KindPlan(
                before=(
                    freeze_other_periods,
                    advance_year,
                    start_from_last_year,
                    unread_from_last_year,
                    start_emission_tax,
                ),
                solver=positive_rate(solver or backend_solver),
                strategy=strategy or BackendStrategy(),
                check=check_year,
            ),
        },
    )


def manage_one_year(
    solver: Solver | None = None, strategy: Strategy | None = None
) -> Recipe:
    """``manage_years`` for 2015 only: GAMS's one-year run."""
    return manage_years(2015, solver, strategy)
