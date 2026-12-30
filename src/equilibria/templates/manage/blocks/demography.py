"""MANAGE's demography (design, group K).

``ManageDemography`` writes (``data/manage/gams/inc/model.inc``):

- ``e_Birth`` (:2184), on the first age class: the new borns are last year's
  working-age population times the birth rate,
  ``popAge = brateU·pop.l("P1564", t-1)``;
- ``e_popAge`` (:2190), on the other age classes: last year's next younger
  class times the survival rate, ``popAge(age) = popAge.l(age-1, t-1)·
  drate(age)`` (no climate damages: ``ifDmg = 0``);
- ``e_pop`` (:2199), the cohorts as sums of age classes (``mapAge``);
  ``e_hpop`` (:2205), each household's population is its base share of the
  total; ``e_deprate`` (:1673), the dependency ratios.

``e_Birth`` and ``e_popAge`` are pins: their right sides are numbers. The lags
``popAge.l(t-1)`` and ``pop.l(t-1)`` are fixed variables at last year's level
(``<var>_lag``); ``brateU`` and ``drate`` are fixed variables with a level of
their own in every solved year (``calibration.SOLVE_YEAR_FIXED``), which
``steps.advance_year`` sets.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import _add, declare, declare_lag

DEMOGRAPHY_FAMILIES: tuple[str, ...] = (
    "e_popAge", "e_Birth", "e_pop", "e_hpop", "e_deprate",
)  # fmt: skip

# GAMS's domains of the variables ManageDemography declares (model.inc:473-474,
# 470, 528)
DEMOGRAPHY_VARIABLES: dict[str, tuple[str, ...]] = {
    "popAge": ("age",), "pop": ("cohorts",), "hpop": ("h",), "deprate": ("cohorts",),
}  # fmt: skip

DEMOGRAPHY_LAGS: dict[str, tuple[str, ...]] = {"popAge": ("age",), "pop": ("cohorts",)}

DEMOGRAPHY_RATES: dict[str, tuple[str, ...]] = {"brateU": (), "drate": ("age",)}

# GAMS names these cohorts in the rows (model.inc:1674, 2185, 2206)
WORKING_AGE, TOTAL = "P1564", "ptotl"


class ManageDemography(LevelBlock):
    """Population by age, cohort and household."""

    name: str = Field(default="ManageDemography")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = ["age", "cohorts", "h"]
        self.uses = []

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        for var, dom in DEMOGRAPHY_VARIABLES.items():
            declare(self, variables, var, dom, tuple(len(el[d]) for d in dom))
        for var, dom in DEMOGRAPHY_LAGS.items():
            declare_lag(self, variables, var, dom, tuple(len(el[d]) for d in dom))
        for var, dom in DEMOGRAPHY_RATES.items():
            shape = tuple(len(el[d]) for d in dom)
            rate = np.broadcast_to(np.asarray(self.value(var), dtype=float), shape)
            _add(variables, var, dom, rate, rate, rate)

        ages, cohorts = el["age"], el["cohorts"]
        # GAMS labels are case-insensitive: "ptotl" is the element pTotl
        (total,) = [c for c in cohorts if c.lower() == TOTAL.lower()]
        (working,) = [c for c in cohorts if c.lower() == WORKING_AGE.lower()]
        in_cohort = {
            c: [ages[k] for k in np.nonzero(self.value("mapAge")[:, j])[0]]
            for j, c in enumerate(cohorts)
        }
        hpop0 = dict(zip(el["h"], self.value("p_hpop0"), strict=True))
        pop0 = dict(zip(cohorts, self.value("p_pop0"), strict=True))

        def row(lhs: Any, rhs: Any) -> Any:
            return lhs - rhs == 0

        def birth(m: Any, idx: tuple[str, ...]) -> Any:
            (a,) = idx
            if a != ages[0]:  # ord(age) eq 1
                return None
            return row(m.popAge[a], m.brateU * m.pop_lag[working])

        def popage(m: Any, idx: tuple[str, ...]) -> Any:
            (a,) = idx
            k = ages.index(a)
            if k == 0:  # ord(age) > 1
                return None
            return row(m.popAge[a], m.popAge_lag[ages[k - 1]] * m.drate[a])

        def pop(m: Any, idx: tuple[str, ...]) -> Any:
            (c,) = idx
            return row(m.pop[c], sum(m.popAge[a] for a in in_cohort[c]))

        def hpop(m: Any, idx: tuple[str, ...]) -> Any:
            (h,) = idx
            return row(m.hpop[h], hpop0[h] / pop0[total] * m.pop[total])

        def deprate(m: Any, idx: tuple[str, ...]) -> Any:
            (c,) = idx
            return row(m.deprate[c], m.pop[c] / m.pop[working])

        return [
            eq("e_popAge", ("age",), popage),
            eq("e_Birth", ("age",), birth),
            eq("e_pop", ("cohorts",), pop),
            eq("e_hpop", ("h",), hpop),
            eq("e_deprate", ("cohorts",), deprate),
        ]
