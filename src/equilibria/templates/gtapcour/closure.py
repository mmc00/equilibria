"""GTAPCOUR's closure class (ADR-0012): the six closures the template knows.

A closure name is three switches (``cmf.expected_cells``):

- ``en`` / ``ne``: firms enter and exit (``entryslack`` fixed, ``firms`` free)
  or the number of firms is fixed;
- ``fe`` / ``un``: full employment, or unemployment of UnSkLab in MOR at a
  fixed real wage;
- ``nr`` / ``tr``: no tax-revenue rule (``tp`` fixed) or a fixed tax-revenue
  ratio (``del_ttaxr`` fixed).

All six are in parity with GEMPACK; free swaps are not offered (advanced
closures go through ``@overwrite``, ADR-0004).
"""

from __future__ import annotations

from typing import Any

from pydantic import model_validator

from equilibria.contracts import ModelClosureConfig
from equilibria.templates.gtap6.closure import reject_unused_fields
from equilibria.templates.gtapcour.cmf import Closure


class GtapcourClosureConfig(ModelClosureConfig):
    """A GTAPCOUR closure: one of ``cmf.CLOSURES`` (see the module docstring)."""

    closure: Closure = "enfenr"

    @model_validator(mode="after")
    def _only_the_closure_reaches_the_model(self) -> GtapcourClosureConfig:
        reject_unused_fields(self, "gtapcour")
        return self

    @classmethod
    def _named(cls, closure: Closure, changes: dict[str, Any]) -> GtapcourClosureConfig:
        base: dict[str, Any] = {"name": closure, "closure": closure}
        return cls(**{**base, **changes})

    @classmethod
    def enfenr(cls, **changes: Any) -> GtapcourClosureConfig:
        """Entry, full employment, no tax-revenue rule (the default)."""
        return cls._named("enfenr", changes)

    @classmethod
    def enfetr(cls, **changes: Any) -> GtapcourClosureConfig:
        """Entry, full employment, a fixed tax-revenue ratio."""
        return cls._named("enfetr", changes)

    @classmethod
    def enuntr(cls, **changes: Any) -> GtapcourClosureConfig:
        """Entry, unemployment of UnSkLab in MOR, a fixed tax-revenue ratio."""
        return cls._named("enuntr", changes)

    @classmethod
    def nefenr(cls, **changes: Any) -> GtapcourClosureConfig:
        """A fixed number of firms, full employment, no tax-revenue rule."""
        return cls._named("nefenr", changes)

    @classmethod
    def nefetr(cls, **changes: Any) -> GtapcourClosureConfig:
        """A fixed number of firms, full employment, a fixed tax-revenue ratio."""
        return cls._named("nefetr", changes)

    @classmethod
    def neuntr(cls, **changes: Any) -> GtapcourClosureConfig:
        """A fixed number of firms, unemployment in MOR, a fixed tax-revenue ratio."""
        return cls._named("neuntr", changes)
