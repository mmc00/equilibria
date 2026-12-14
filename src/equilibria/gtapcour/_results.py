"""``results`` and ``shock`` of the gtapcour door: gtap6's, on GTAPCOUR's
TABLO, step path and reports (``equilibria.gtap6._results.PathModel``).

``results(ex)`` combines the exercise's K-step path with a 2K-step path it
runs itself (Richardson), the numbers the parity tests compare with GEMPACK;
``richardson=False`` reads the K-step path alone, with its step error.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from equilibria.gtap6._results import Gtap6Results, PathModel, check_shock, read_results
from equilibria.templates.gtapcour.closure import GtapcourClosureConfig
from equilibria.templates.gtapcour.cmf import Closure, domains, expected_cells
from equilibria.templates.gtapcour.data import GtapcourData
from equilibria.templates.gtapcour.reports import path_states
from equilibria.templates.gtapcour.reports import results as path_results
from equilibria.templates.gtapcour.template import (
    gtapcour_path,
    levels_shock,
    refuse_shock,
)


class GtapcourResults(Gtap6Results):
    """% changes (or changes) of a solved GTAPCOUR exercise by GEMPACK variable,
    with gtap6's ``tables`` and ``summary`` (``Gtap6Results``); the Cournot
    variables (``firms``, ``markup`` ...) are in ``tables`` over ``OLIG_COMM``."""


def _gtapcour() -> PathModel:
    return PathModel(
        name="gtapcour",
        domains=domains,
        path=gtapcour_path,
        path_states=path_states,
        reports=path_results,
        data=lambda template: template.cournot_data(),
        exogenous=expected_cells,
        levels_shock=levels_shock,
        closure_name=lambda c: c.closure if isinstance(c, GtapcourClosureConfig) else c,
    )


def results(ex: Any, *, richardson: bool = True) -> GtapcourResults:
    """The results of the solved GTAPCOUR exercise ``ex`` (see the module
    docstring). Raises ``RuntimeError`` before ``ex.run()`` or when a period did
    not solve (``Exercise.require_solved``). The large FTA
    shocks need more steps for the same precision: the parity tests walk
    them in 8/16 steps on Pyomo (``gtapcour_path(steps=8)``) and as a Hermite
    path of 8 nodes on JAX (``replicate``)."""
    out = read_results(ex, _gtapcour(), richardson=richardson)
    return GtapcourResults(tables=out.tables, summary=out.summary)


def shock(
    gempack: Mapping[str, Mapping[Any, float]],
    data: GtapcourData,
    closure: Closure | GtapcourClosureConfig,
) -> dict:
    """``gempack`` (``{GEMPACK variable: {cell: % change}}``) as the exercise's
    shock, after checking it as gtap6's ``shock`` does: every variable is one
    of GTAPCOUR's, every label is in its set and every cell is exogenous in
    ``closure`` (which ``firms`` and ``entryslack`` cells are depends on it).
    A one-index cell can be a plain string; variable names take any case.
    A shock GTAPCOUR's levels rows do not hold for (``oscale``, ``mkupslack``,
    or an output or value-added shifter that reaches an oligopoly cell) is
    refused here too (``template.refuse_shock``), before any build or solve."""
    out = check_shock(gempack, data, closure, _gtapcour())
    refuse_shock(out, data.olig)
    return out
