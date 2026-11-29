"""The variables MANAGE's rows read that GAMS holds fixed in the 2015 solve and
no block group declares (``calibration.INSTRUMENT_VARIABLES``): margins, stock
changes, world prices and the emission instruments.

``ManageInstruments`` declares them with their free masks (``<var>_free``,
from GAMS's bounds: every cell fixed in GHA), at their 2014 level; the year
step (``steps.advance_year``) moves a fixed cell to its 2015 value. It writes
no row.
"""

from __future__ import annotations

from typing import Any

from pydantic import Field

from equilibria.blocks._levels import LevelBlock
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import declare
from equilibria.templates.manage.calibration import INSTRUMENT_VARIABLES, domains_of


class ManageInstruments(LevelBlock):
    """Fixed variables of the 2015 solve no group declares."""

    name: str = Field(default="ManageInstruments")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = sorted(
            {d for v in INSTRUMENT_VARIABLES for d in domains_of(v)}
        )
        self.uses = []

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        for var in INSTRUMENT_VARIABLES:
            dom = domains_of(var)
            shape = tuple(len(set_manager.get(d).elements) for d in dom)
            declare(self, variables, var, dom, shape)
        return []
