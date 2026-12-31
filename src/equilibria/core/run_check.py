"""What was measured at the point a solve left, and whether it is an answer.

A solver can say "optimal" at a wrong point: a complementarity row may stay unmet
while its partner sits at a bound the model only sets to keep the solver away from
zero. On GTAP 40x10 PATH did so with a row 1.095 off (MAR-371). Walras' law is the
one identity no row imposes, so it catches the error whatever its cause.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Largest Walras gap of a solved period, as a share of the income it is measured
#: against. Measured on GTAP (income ~20): right points reach 3e-9 of it, altertax
#: 3e-7; the wrong 40x10 points were 4e-4 and 1.5e-2 off.
WALRAS_RTOL = 1e-5

#: A row further than this from its bound is reported (not a failure by itself: a
#: row may stay unmet at a corner the model means, such as an absent flow).
ROW_TOL = 1e-6


@dataclass(frozen=True)
class RunCheck:
    """``gap`` is the Walras gap (``None``: the model could not measure it) and
    ``income`` its scale; ``on_floor`` the free variables at a positive lower bound;
    ``sign_changes`` the quantities and prices whose sign is not last year's (``None``:
    the model has no year before, or does not look). ``every_row``: the model has no
    corner where a row may stay unmet, so one that does is a failure."""

    period: str
    gap: float | None
    income: float
    worst_row: str = ""
    worst_residual: float = 0.0
    on_floor: tuple[str, ...] = ()
    sign_changes: tuple[str, ...] | None = None
    every_row: bool = False

    @property
    def balanced(self) -> bool:
        """The Walras gap is zero, as far as the solver's tolerance goes."""
        return (
            self.gap is not None
            and math.isfinite(self.gap)
            and abs(self.gap) <= WALRAS_RTOL * abs(self.income)
        )

    @property
    def problem(self) -> str | None:
        """Why the point is not an answer, or ``None``."""
        if self.every_row and not self.worst_residual <= ROW_TOL:
            return f"row {self.worst_row} is off by {self.worst_residual:.1e}"
        if self.gap is None or self.balanced:
            return None
        text = f"walras {self.gap:.1e}, should be 0"
        if self.worst_row:
            text += f"; worst row {self.worst_row} off by {self.worst_residual:.1e}"
        return text
