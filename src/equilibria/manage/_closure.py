"""``ClosureConfig``: a name for MANAGE's closure (the door contract asks for one)."""

from __future__ import annotations

from typing import Any

from equilibria.contracts import ModelClosureConfig


class ClosureConfig(ModelClosureConfig):
    """Describes MANAGE's one-year closure; nothing reads it.

    The closure is GAMS's: the free masks of the template (``<var>_free``, the 2015
    bounds) and, for a shock, the cells its file fixes (``shocks.hold_cells``). There
    is no closure switch in the model, so this class holds only a name and a label.
    """

    name: str = "manage_one_year"
    numeraire: str = "er"  # MANAGE fixes the exchange rate (design, group J)

    @classmethod
    def manage_default(cls, **changes: Any) -> ClosureConfig:
        """The one-year baseline closure, with ``changes`` on top."""
        return cls(**changes)
