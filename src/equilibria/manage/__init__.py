"""The MANAGE-WB door: everything to load, build, shock and read a MANAGE exercise.

It only gathers the existing pieces (ADR-0012), so you still build each one and see it::

    from equilibria.manage import (
        Change, ClosureConfig, Exercise, ManageTemplate, Shock, cells_over, load,
        manage_shock_year, results, shock,
    )

    data = load("gha_gtap9")
    s = Shock("tariff_cut", (Change("tImp", cells_over("iImp"), scale=0.8),), steps=3)
    closure = ClosureConfig.baseline().holding(s, data)
    ex = Exercise(
        ManageTemplate(dataset=data, closure=closure),
        manage_shock_year(steps=s.steps),
        shock=shock(s, data, closure),
    )
    ex.run()
    results(ex)  # macro summary, 2014 against 2015; .tables["xp"] and every variable

    replicate("vat_up").over_tolerance()  # [] = replicates GAMS

A ``Shock`` is a GAMS shock file written as data: each ``Change`` fixes its cells
at ``scale`` times last year's level plus ``add``. ``holding`` holds the cells
the shock fixes that the baseline leaves free. Every name is the same object as
in its own module (``ClosureConfig`` is ``templates.manage.closure.
ManageClosureConfig``, ``load`` is ``templates.manage.data.load_manage``), except
``results``, ``ManageResults``, ``shock``, ``replicate``, ``ManageReplication``
and ``experiments``, which are new. The old import paths keep working.
"""

from __future__ import annotations

from equilibria.core.exercise import Exercise
from equilibria.manage._replicate import ManageReplication, experiments, replicate
from equilibria.manage._results import ManageResults, results
from equilibria.manage._shock import shock
from equilibria.templates.manage.closure import ManageClosureConfig as ClosureConfig
from equilibria.templates.manage.data import load_manage as load
from equilibria.templates.manage.recipe import manage_one_year
from equilibria.templates.manage.shocks import (
    SHOCKS,
    Change,
    Shock,
    cell,
    cells_over,
    manage_shock_year,
)
from equilibria.templates.manage.template import ManageTemplate

__all__ = [
    "SHOCKS",
    "Change",
    "ClosureConfig",
    "Exercise",
    "ManageReplication",
    "ManageResults",
    "ManageTemplate",
    "Shock",
    "cell",
    "cells_over",
    "experiments",
    "load",
    "manage_one_year",
    "manage_shock_year",
    "replicate",
    "results",
    "shock",
]
