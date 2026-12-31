"""The MANAGE-WB door: everything to load, build, shock and read a MANAGE exercise.

It only gathers the existing pieces (ADR-0012), so you still build each one and see it::

    from equilibria.manage import (
        Change, ClosureConfig, Exercise, MANAGE, Shock, cells_over, load,
        manage_shock_year, results, shock,
    )

    data = load("gha_gtap9")
    s = Shock("tariff_cut", (Change("tImp", cells_over("iImp"), scale=0.8),), steps=3)
    closure = ClosureConfig.baseline().holding(s, data)
    ex = Exercise(
        MANAGE(dataset=data, closure=closure),
        manage_shock_year(steps=s.steps),
        shock=shock(s, data, closure),
    )
    ex.run()
    results(ex)  # macro summary, 2014 against 2015; .tables["xp"] and every variable

    check_steps(ex)  # empty: the same solution with shorter steps
    replicate("vat_up").over_tolerance()  # [] = replicates GAMS

Several years, to 2030, start from ``load("gha_gtap9_years")``::

    base = MANAGE(dataset=load("gha_gtap9_years"))
    bau = Exercise(base, manage_years(2030))
    policy = policy_exercise(SHOCKS["vat_up"], 2016, 2030, base)  # real GDP free
    target = target_exercise(0.10, 2030, base)  # emissions held, the tax found
    bau.run(); policy.run()
    results(policy).against(results(bau))  # percent, year by year

    colombia = build_country("COL")  # a country of GTAP 9, with no GAMS

    own = project(load("gha_gtap9_years"), gdp_growth={2016: 5.0})  # your own path
    # a policy on it: policy_exercise(..., MANAGE(dataset=own), baseline=its baseline)

``MANAGE(..., backend="family")`` runs the same exercise on JAX, with no Pyomo
model and no other change; ``replicate(name, backend="family")`` does it too.

A ``Shock`` is a GAMS shock file written as data: each ``Change`` fixes its cells
at ``scale`` times last year's level plus ``add``. ``holding`` holds the cells
the shock fixes that the baseline leaves free. Every name is the same object as
in its own module (``ClosureConfig`` is ``templates.manage.closure.
MANAGEClosureConfig``, ``load`` is ``templates.manage.data.load_manage``), except
``results``, ``MANAGEResults``, ``shock``, ``replicate``, ``MANAGEReplication``
``check_steps`` and ``experiments``, which are new. The old import paths keep working.
"""

from __future__ import annotations

from equilibria.core.exercise import Exercise
from equilibria.manage._check import check_steps
from equilibria.manage._replicate import MANAGEReplication, experiments, replicate
from equilibria.manage._results import MANAGEResults, results
from equilibria.manage._shock import shock
from equilibria.templates.manage.build.country import build_country
from equilibria.templates.manage.closure import MANAGEClosureConfig as ClosureConfig
from equilibria.templates.manage.data import load_manage as load
from equilibria.templates.manage.projection import project
from equilibria.templates.manage.recipe import manage_one_year, manage_years
from equilibria.templates.manage.shocks import (
    SHOCKS,
    Change,
    Shock,
    cell,
    cells_over,
    manage_shock_year,
    policy_exercise,
    target_exercise,
)
from equilibria.templates.manage.template import MANAGE

__all__ = [
    "SHOCKS",
    "Change",
    "ClosureConfig",
    "Exercise",
    "MANAGEReplication",
    "MANAGEResults",
    "MANAGE",
    "Shock",
    "build_country",
    "cell",
    "cells_over",
    "check_steps",
    "experiments",
    "load",
    "manage_one_year",
    "manage_shock_year",
    "manage_years",
    "policy_exercise",
    "project",
    "replicate",
    "results",
    "shock",
    "target_exercise",
]
