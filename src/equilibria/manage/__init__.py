"""The MANAGE-WB door: everything to load, build, run and read a MANAGE exercise.

It only gathers the existing pieces (ADR-0012): you still build each one and see it::

    from equilibria.manage import Exercise, ManageTemplate, manage_one_year, results

    ex = Exercise(ManageTemplate(), manage_one_year())
    ex.run()  # 2014 calibrated, 2015 solved (Ghana, GTAP 9)
    results(ex).tables["pcons"]  # one column per year

    from equilibria.manage import shock_exercise

    ex = shock_exercise("vat_up")  # a shock of data/manage/gha_gtap9_shocks
    ex.run()

Every name is the same object as in its own module (``templates.manage``), except
``load``, ``results`` and ``ClosureConfig``, which are new. ``ClosureConfig`` only
describes the closure: MANAGE's closure lives in the template's free masks and the
shock's hold cells, and the template does not read this class. The old import paths
keep working.
"""

from __future__ import annotations

from equilibria.core.exercise import Exercise
from equilibria.manage._closure import ClosureConfig
from equilibria.manage._load import load
from equilibria.manage._results import ManageResults, results
from equilibria.templates.manage.recipe import manage_one_year
from equilibria.templates.manage.shocks import (
    SHOCKS,
    manage_shock_year,
    shock_exercise,
)
from equilibria.templates.manage.template import ManageTemplate

__all__ = [
    "SHOCKS",
    "ClosureConfig",
    "Exercise",
    "ManageResults",
    "ManageTemplate",
    "load",
    "manage_one_year",
    "manage_shock_year",
    "results",
    "shock_exercise",
]
