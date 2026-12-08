"""GTAP 6.2's closure class (ADR-0012): the two closures the template knows.

``std`` is the standard closure of Purdue's ``init.cmf``; ``unemp`` swaps the
real wage of UnSkLab in EU_28 for its employment (``cmf.UNEMP_SWAP``). Both are
in parity with GEMSIM; free swaps are not offered (advanced closures go through
``@overwrite``, ADR-0004).
"""

from __future__ import annotations

from typing import Any

from pydantic import model_validator

from equilibria.contracts import ModelClosureConfig
from equilibria.templates.gtap6.cmf import Closure

UNUSED_FIELDS: tuple[str, ...] = (
    "numeraire", "numeraire_mode", "capital_mobility", "fixed", "endogenous",
)  # fmt: skip


def reject_unused_fields(
    config: ModelClosureConfig, model: str, defined_in: str = "cmf.expected_cells"
) -> None:
    """The template reads ``closure`` only: a change to another closure field
    would be dropped in silence, so it is an error (gtap6, gtapcour, manage)."""
    base = ModelClosureConfig()
    changed = [f for f in UNUSED_FIELDS if getattr(config, f) != getattr(base, f)]
    if changed:
        raise ValueError(
            f"{model}: {changed} cannot be changed: the closure is one of the "
            f"validated ones ({defined_in}); other closures go through "
            "@overwrite (ADR-0004)"
        )


class Gtap6ClosureConfig(ModelClosureConfig):
    """A GTAP 6.2 closure: ``std`` or ``unemp`` (``cmf.expected_cells``)."""

    closure: Closure = "std"

    @model_validator(mode="after")
    def _only_the_closure_reaches_the_model(self) -> Gtap6ClosureConfig:
        reject_unused_fields(self, "gtap6")
        return self

    @classmethod
    def std(cls, **changes: Any) -> Gtap6ClosureConfig:
        """The standard closure, with ``changes`` on top."""
        base: dict[str, Any] = {"name": "std", "closure": "std"}
        return cls(**{**base, **changes})

    @classmethod
    def unemp(cls, **changes: Any) -> Gtap6ClosureConfig:
        """Unemployment of UnSkLab in EU_28 at a fixed real wage, with ``changes``."""
        base: dict[str, Any] = {"name": "unemp", "closure": "unemp"}
        return cls(**{**base, **changes})
