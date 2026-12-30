"""The GTAP door: everything to load, build, shock and read a GTAP exercise.

It only gathers the existing pieces (ADR-0012): you still build each one and see it::

    from equilibria.gtap import ClosureConfig, Exercise, GTAP, gtap_static, load, results, shock

    params, closure = load("nus333"), ClosureConfig.gtap_default()
    ex = Exercise(
        GTAP(params, closure, residual_region="ROW"),
        gtap_static("gtap", solve_check=True),
        shock=shock({"tms": {("MFG", "USA", "ROW"): 10.0}}, params, closure),
    )
    ex.run()
    results(ex)  # EV, real GDP and trade by region; .tables["qo"] and the rest

``shock`` takes GEMPACK names (``tms(i,s,d)``, ``to``, ``qe``...) and checks them
before any build; ``rate_cut`` writes RunGTAP's ``rate%`` out as ``tms`` cells;
``ClosureConfig.unemp({"LABOR": ["USA"]})`` is the unemployment closure (GEMPACK's
``swap qe = pebfactreal``) with no ``@overwrite`` to write. ``experiments(dataset)``
lists the GEMSIM runs recorded in the repository and
``replicate(dataset, experiment).over_tolerance()`` reruns one and compares every
cell (``[]`` = replicates GEMSIM). ``welfare_decomposition(ex)`` splits each region's EV into
taxes, terms of trade, technology and the rest, as GEMPACK's ``decomp.har``.

Every name is the same object as in its own module (``ClosureConfig`` is
``templates.gtap.gtap_contract.GTAPClosureConfig``, ``experiments`` is
``templates.gtap.cmf.experiments``, ``rate_cut`` is ``templates.gtap.rate_cut.rate_cut``),
except ``load``, ``results``, ``shock``, ``replicate``, ``GTAPReplication``,
``welfare_decomposition``, ``WelfareDecomposition`` and ``WelfarePath``, which are
new. The old import paths keep working.
"""

from __future__ import annotations

from equilibria.blocks.gtap.overwrite import overwrite
from equilibria.core.exercise import Exercise
from equilibria.gtap._load import load
from equilibria.gtap._replicate import GTAPReplication, replicate
from equilibria.gtap._results import GTAPResults, results
from equilibria.gtap._shock import shock
from equilibria.gtap._welfare import (
    WelfareDecomposition,
    WelfarePath,
    welfare_decomposition,
)
from equilibria.report import summary
from equilibria.templates.gtap.cmf import experiments
from equilibria.templates.gtap.gtap_contract import GTAPClosureConfig as ClosureConfig
from equilibria.templates.gtap.rate_cut import rate_cut
from equilibria.templates.gtap.recipe import gtap_static
from equilibria.templates.gtap.template import GTAP
from equilibria.templates.gtap.welfare_regional import regional_ev

__all__ = [
    "ClosureConfig",
    "Exercise",
    "GTAP",
    "GTAPResults",
    "GTAPReplication",
    "WelfareDecomposition",
    "WelfarePath",
    "experiments",
    "gtap_static",
    "load",
    "overwrite",
    "rate_cut",
    "regional_ev",
    "replicate",
    "results",
    "shock",
    "summary",
    "welfare_decomposition",
]
