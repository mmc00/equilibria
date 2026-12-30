"""MANAGE's closure class (ADR-0012): the baseline, and the cells a shock holds.

MANAGE has two validated closures. GAMS's task Baseline (the cells fixed in its
solve, ``MANAGEData.closure_cells``) holds real GDP at its target and finds the
labour productivity that reaches it. Its task Simulation keeps that productivity
and lets GDP move (``MANAGEData.simulation``): the one for a policy. A shock that fixes a cell the baseline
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
    """The baseline or simulation closure, plus the cells ``hold`` fixes."""

    closure: Literal["baseline", "simulation"] = "baseline"
    hold: Hold = ()
    ghg_cut: float | None = None

    @model_validator(mode="after")
    def _only_the_closure_reaches_the_model(self) -> MANAGEClosureConfig:
        reject_unused_fields(self, "manage", "the baseline plus shocks.hold_cells")
        return self

    @classmethod
    def baseline(cls, **changes: Any) -> MANAGEClosureConfig:
        """GAMS's task Baseline, with ``changes`` on top."""
        base: dict[str, Any] = {"name": "baseline", "closure": "baseline"}
        return cls(**{**base, **changes})

    @classmethod
    def simulation(cls, **changes: Any) -> MANAGEClosureConfig:
        """GAMS's task Simulation, with ``changes`` on top: real GDP is free and
        labour productivity stays at the baseline's level of each year."""
        base: dict[str, Any] = {"name": "simulation", "closure": "simulation"}
        return cls(**{**base, **changes})

    @classmethod
    def ghg_target(cls, cut: float, **changes: Any) -> MANAGEClosureConfig:
        """``simulation`` with total greenhouse gases held on a path below the
        baseline's, and the emission tax that reaches it free
        (``MANAGEData.ghg_target``, GAMS's ``redGhg.inc``)."""
        base: dict[str, Any] = {"name": "ghg_target", "ghg_cut": cut}
        return cls.simulation(**{**base, **changes})

    def holding(self, shock: Shock, data: MANAGEData) -> MANAGEClosureConfig:
        """This closure with the cells ``shock`` fixes that the baseline leaves
        free held (``shocks.hold_cells``)."""
        from equilibria.templates.manage.shocks import hold_cells

        return self.model_copy(update={"hold": hold_cells(shock, data)})
