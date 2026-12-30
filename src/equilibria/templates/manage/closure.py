"""MANAGE's closure class (ADR-0012): the baseline, and the cells a shock holds.

MANAGE has one validated closure, GAMS's task Baseline (the cells fixed in its
2015 solve, ``MANAGEData.closure_cells``). A shock that fixes a cell the baseline
leaves free (``gov_spending`` fixes ``rshrGDP(gov)``) must take it out of the
free cells, as GAMS's shock file does with ``.fx``: ``holding(shock, data)``
returns the baseline with those cells held (``shocks.hold_cells``). Other
closures go through ``@overwrite`` (ADR-0004).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

from pydantic import model_validator

from equilibria.contracts import ModelClosureConfig
from equilibria.templates.gtap6.closure import reject_unused_fields

if TYPE_CHECKING:
    from equilibria.templates.manage.data import MANAGEData
    from equilibria.templates.manage.shocks import Shock

Hold = tuple[tuple[str, tuple[str, ...]], ...]


class MANAGEClosureConfig(ModelClosureConfig):
    """The baseline closure, plus the cells ``hold`` fixes in the solve year."""

    closure: Literal["baseline"] = "baseline"
    hold: Hold = ()

    @model_validator(mode="after")
    def _only_the_closure_reaches_the_model(self) -> MANAGEClosureConfig:
        reject_unused_fields(self, "manage", "the baseline plus shocks.hold_cells")
        return self

    @classmethod
    def baseline(cls, **changes: Any) -> MANAGEClosureConfig:
        """GAMS's task Baseline, with ``changes`` on top."""
        base: dict[str, Any] = {"name": "baseline", "closure": "baseline"}
        return cls(**{**base, **changes})

    def holding(self, shock: Shock, data: MANAGEData) -> MANAGEClosureConfig:
        """This closure with the cells ``shock`` fixes that the baseline leaves
        free held (``shocks.hold_cells``)."""
        from equilibria.templates.manage.shocks import hold_cells

        return self.model_copy(update={"hold": hold_cells(shock, data)})
