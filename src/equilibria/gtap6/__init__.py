"""The GTAP 6.2 door: everything to load, build, shock and read a GTAP 6.2 exercise.

It only gathers the existing pieces (ADR-0012), so you still build each one and see it::

    from equilibria.gtap6 import ClosureConfig, Exercise, Gtap6, gtap6_path, load, results, shock

    data, closure = load("gtap6_3x3"), ClosureConfig.std()
    ex = Exercise(
        Gtap6(dataset=data, closure=closure),
        gtap6_path(),
        shock=shock({"tms": {("Food", "EU_28", "ROW"): -10.0}}, data, closure),
    )
    ex.run()
    results(ex)  # summary by region; .tables["qo"] and every GEMPACK variable

    replicate("gtap6_3x3", "tariff_std").over_tolerance()  # [] = replicates GEMSIM

``results`` combines the exercise's path with a path of twice the steps
(Richardson), the numbers the parity tests compare with GEMSIM;
``results(ex, richardson=False)`` reads the one path, faster, with its step
error. Every name is the same object as in its own module (``ClosureConfig`` is
``templates.gtap6.closure.Gtap6ClosureConfig``, ``load`` is
``templates.gtap6.data.load_gtap6``), except ``results``, ``Gtap6Results``,
``shock`` and ``replicate``, which are new. The old import paths keep working.
"""

from __future__ import annotations

from equilibria.core.exercise import Exercise
from equilibria.gtap6._replicate import replicate
from equilibria.gtap6._results import Gtap6Results, results, shock
from equilibria.templates.gtap6.closure import Gtap6ClosureConfig as ClosureConfig
from equilibria.templates.gtap6.cmf import experiments
from equilibria.templates.gtap6.data import load_gtap6 as load
from equilibria.templates.gtap6.recipe import gtap6_path
from equilibria.templates.gtap6.template import Gtap6

__all__ = [
    "ClosureConfig",
    "Exercise",
    "Gtap6",
    "Gtap6Results",
    "experiments",
    "gtap6_path",
    "load",
    "replicate",
    "results",
    "shock",
]
