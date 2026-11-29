"""MANAGE's recipe: the one-year run, 2014 calibrated, 2015 solved (design,
"Recipe manage_one_year").

GAMS loops over ``ts = {2015}`` only (``run.gms:112``): 2014 is the calibrated
base, never solved, and its residual is the calibration identity. The periods
are named after the GDX year labels, so the comparison reads them directly.
"""

from __future__ import annotations

from equilibria.core.recipe import KindPlan, Period, Recipe, Solver
from equilibria.core.steps import freeze_other_periods
from equilibria.solver.ipopt import ipopt
from equilibria.templates.manage.steps import (
    advance_year,
    start_from_last_year,
    unread_from_last_year,
)


def manage_one_year(solver: Solver | None = None) -> Recipe:
    """``2014`` (calibrate, no solve) then ``2015`` (step): the exogenous cells
    and the lags moved to 2015, the start point built as ``resLastYear.inc``
    builds it (the free cells, then those no row reads, which GAMS reports
    at that level), then the solve."""
    return Recipe(
        periods=(Period("2014", "calibrate"), Period("2015", "step")),
        plans={
            "calibrate": KindPlan(before=(freeze_other_periods,)),
            "step": KindPlan(
                before=(
                    freeze_other_periods,
                    advance_year,
                    start_from_last_year,
                    unread_from_last_year,
                ),
                solver=solver or ipopt(),
            ),
        },
    )
