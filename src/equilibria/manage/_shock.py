"""shock() of the manage door: a ``Shock`` checked before any build or solve."""

from __future__ import annotations

from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import MANAGEData
from equilibria.templates.manage.shocks import Key, Shock, checked_levels


def shock(
    s: Shock, data: MANAGEData, closure: MANAGEClosureConfig
) -> dict[str, dict[Key, tuple[float, float]]]:
    """The exercise's shock (``s.levels(data)``), after checking that every
    variable is one of the run's, every change reaches at least one cell, every
    cell is fixed in the solve year (by the baseline or by ``closure.hold``) and
    ``s.steps >= 1``. A cell the baseline leaves free needs
    ``ClosureConfig.baseline().holding(shock, data)``."""
    return checked_levels(s, data, closure.hold)
