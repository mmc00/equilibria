"""The GTAPCOUR door: everything to load, build, shock and read a GTAPCOUR exercise.

GTAPCOUR is RunGTAP's GTAP 6.1 with a Cournot oligopoly. The door only gathers
the existing pieces (ADR-0012), so you still build each one and see it::

    from equilibria.gtapcour import ClosureConfig, Exercise, Gtapcour, gtapcour_path, load, results, shock

    data, closure = load("gtapcour_28x3"), ClosureConfig.enfenr()
    ex = Exercise(
        Gtapcour(dataset=data, closure=closure),
        gtapcour_path(),
        shock=shock({"tms": {("txt", "EU", "MOR"): -50.0}}, data, closure),
    )
    ex.run()
    results(ex)  # summary by region; .tables["firms"] and every GEMPACK variable

    replicate("gtapcour_28x3", "endow_enfenr").over_tolerance()  # [] = replicates GEMPACK

``results`` combines the exercise's path with a path of twice the steps
(Richardson), the numbers the parity tests compare with GEMPACK;
``results(ex, richardson=False)`` reads the one path, faster, with its step
error. Every name is the same object as in its own module (``ClosureConfig`` is
``templates.gtapcour.closure.GtapcourClosureConfig``, ``load`` is
``templates.gtapcour.data.load_gtapcour``), except ``results``,
``GtapcourResults``, ``shock`` and ``replicate``, which are new. The old import
paths keep working.
"""

from __future__ import annotations

from equilibria.core.exercise import Exercise
from equilibria.gtapcour._replicate import replicate
from equilibria.gtapcour._results import GtapcourResults, results, shock
from equilibria.templates.gtapcour.closure import GtapcourClosureConfig as ClosureConfig
from equilibria.templates.gtapcour.cmf import experiments
from equilibria.templates.gtapcour.data import load_gtapcour as load
from equilibria.templates.gtapcour.template import Gtapcour, gtapcour_path

__all__ = [
    "ClosureConfig",
    "Exercise",
    "Gtapcour",
    "GtapcourResults",
    "experiments",
    "gtapcour_path",
    "load",
    "replicate",
    "results",
    "shock",
]
