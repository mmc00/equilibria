"""Cournot oligopoly with a fixed cost and free or fixed entry, in levels.

The levels forms of the Cournot module of RunGTAP's GTAPCOUR
(``data/gtapcour/gempack_rungtap375_irtsprof/gtapcour.tab``, 3938-4195; design:
``specs/templates/gtapcour/changes/archive/2026-12-05-gtapcour-levels-template/
design.md``), for the (sector, region) cells of ``sector_set`` x
``region_set``. The firms of a cell produce with a fixed cost and a constant
marginal cost; ``SCALE`` is the fixed cost over the variable cost at the
current output per firm.

- ``e_cdr`` (E_SCALE): ``CDR (1 + SCALE) = SCALE``, the cost disadvantage ratio;
- ``e_scale`` (CDR_SCALE, ``p_SCALE = -qof``): ``SCALE QOF = S0``;
- ``e_qof`` (OUTPUT_FIRM): ``QOF FIRMS = Q/Q0``, output per firm (1 at base);
- ``e_cv`` (UPD_CVRATIO): ``CV FIRMS = CV0 + MKUPSLACK``, the conjectural
  variation (exact at ``MKUPSLACK = 0``);
- ``e_acm`` (E_AC_MARKUP): ``AC_MARKUP (1 + SCALE)(1 - CV/ε) = 1``, price over
  average cost, with ``ε`` the perceived demand elasticity;
- ``e_mcm`` (E_MC_MARKUP): ``MC_MARKUP = (1 + SCALE) AC_MARKUP``, price over
  marginal cost (the Lerner markup ``1/(1 - CV/ε)``);
- ``e_entry`` (CONSTANT_PROFITS): ``AC_MARKUP = AC0 ENTRYSLACK``. With entry
  (``ENTRYSLACK`` fixed) the markup over average cost, and with it the profit
  share, stays at its base; without entry (``FIRMS`` fixed) the row defines
  ``ENTRYSLACK``;
- ``e_oscale`` (O_SCALE): ``A = OSCALE (1 + S0) QOF/(QOF + S0)``, output per
  unit of input as output per firm moves (exact at ``OSCALE = 1``, with a
  Leontief top nest and the other technology shifters of the cell unmoved).

Ten variables and eight rows: a closure fixes ``OSCALE``, ``MKUPSLACK`` and
``FIRMS`` or ``ENTRYSLACK``, and frees the productivity shifter ``A`` the
template names. The output ``Q``, the elasticity ``ε`` and ``A`` are read; the
template's demand system computes ``ε`` (GTAPCOUR: its Armington shares).
``OSCALE`` and ``MKUPSLACK`` must not be shocked (``refuse_shocks``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LEVEL_FLOOR, LevelBlock, eq
from equilibria.core.symbolic_equations import SymbolicEquation


def cournot_base(
    scale: np.ndarray, cv: np.ndarray, elasticity: np.ndarray
) -> dict[str, np.ndarray]:
    """The base markups of a Cournot cell from its scale ``S``, conjectural
    variation ``CV`` and perceived elasticity ``ε``: ``AC = 1/((1+S)(1-CV/ε))``,
    ``MC = (1+S) AC`` and ``CDR = S/(1+S)``."""
    s, c, e = (np.asarray(a, dtype=float) for a in (scale, cv, elasticity))
    if (c >= e).any():
        raise ValueError("Cournot: CV must be below the perceived elasticity")
    ac = 1.0 / ((1.0 + s) * (1.0 - c / e))
    return {"ac_markup": ac, "mc_markup": (1.0 + s) * ac, "cdr": s / (1.0 + s)}


class Cournot(LevelBlock):
    """Cournot oligopoly with a fixed cost on (sector, region) cells."""

    name: str = Field(default="Cournot")
    sector_set: str
    region_set: str
    # read
    output: str
    elasticity: str
    productivity: str
    # parameters over (sector, region)
    scale0: str = "cournot_s0"
    cv0: str = "cournot_cv0"
    markup0: str = "cournot_acm0"
    output0: str = "cournot_q0"
    # declared
    firms: str = "FIRMS"
    per_firm: str = "QOF"
    scale: str = "SCALE"
    cdr: str = "CDR"
    cv: str = "CV"
    ac_markup: str = "AC_MARKUP"
    mc_markup: str = "MC_MARKUP"
    entry_slack: str = "ENTRYSLACK"
    markup_slack: str = "MKUPSLACK"
    output_scale: str = "OSCALE"
    lower: float = LEVEL_FLOOR

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [self.sector_set, self.region_set]
        self.uses = [self.output, self.elasticity, self.productivity]

    def refuse_shocks(self, shock: Mapping[str, Any]) -> None:
        """Raise on a shock to ``OSCALE`` or ``MKUPSLACK``: their rows are the
        integrals of the TABLO's equations only while they stay at base."""
        for name in (self.output_scale, self.markup_slack):
            if shock.get(name):
                raise ValueError(
                    f"Cournot {self.name}: a shock on {name}: its row is exact "
                    "only at its base value"
                )

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        dom = (self.sector_set, self.region_set)
        shape = (len(set_manager.get(self.sector_set).elements),
                 len(set_manager.get(self.region_set).elements))  # fmt: skip
        for name in (self.scale0, self.cv0, self.markup0, self.output0):
            got = self.value(name).shape
            if got != shape:
                raise ValueError(
                    f"Cournot {self.name}: {name} is {got}, the sets give {shape}"
                )
            self.param(parameters, name, dom)
        for name in (self.firms, self.per_firm, self.ac_markup, self.mc_markup,
                     self.entry_slack, self.output_scale):  # fmt: skip
            self.var(variables, name, dom, shape, lower=self.lower)
        # no row divides by these, GEMPACK bounds nothing, and a database near
        # competition starts them at about 0 (comex_gtap: SCAL 1e-6, CVR < 0)
        for name in (self.scale, self.cdr, self.cv, self.markup_slack):
            self.var(variables, name, dom, shape, lower=-float("inf"))

        def g(m: Any, name: str) -> Any:
            return getattr(m, name)

        def cdr(m: Any, x: tuple[str, ...]) -> Any:
            return g(m, self.cdr)[x] * (1 + g(m, self.scale)[x]) == g(m, self.scale)[x]

        def scale(m: Any, x: tuple[str, ...]) -> Any:
            return g(m, self.scale)[x] * g(m, self.per_firm)[x] == g(m, self.scale0)[x]

        def qof(m: Any, x: tuple[str, ...]) -> Any:
            return (g(m, self.per_firm)[x] * g(m, self.firms)[x]
                    == g(m, self.output)[x] / g(m, self.output0)[x])  # fmt: skip

        def cv(m: Any, x: tuple[str, ...]) -> Any:
            return (g(m, self.cv)[x] * g(m, self.firms)[x]
                    == g(m, self.cv0)[x] + g(m, self.markup_slack)[x])  # fmt: skip

        def acm(m: Any, x: tuple[str, ...]) -> Any:
            return (g(m, self.ac_markup)[x] * (1 + g(m, self.scale)[x])
                    * (1 - g(m, self.cv)[x] / g(m, self.elasticity)[x]) == 1)  # fmt: skip

        def mcm(m: Any, x: tuple[str, ...]) -> Any:
            return (g(m, self.mc_markup)[x]
                    == (1 + g(m, self.scale)[x]) * g(m, self.ac_markup)[x])  # fmt: skip

        def entry(m: Any, x: tuple[str, ...]) -> Any:
            return (g(m, self.ac_markup)[x]
                    == g(m, self.markup0)[x] * g(m, self.entry_slack)[x])  # fmt: skip

        def oscale(m: Any, x: tuple[str, ...]) -> Any:
            s0, q = g(m, self.scale0)[x], g(m, self.per_firm)[x]
            return (g(m, self.productivity)[x]
                    == g(m, self.output_scale)[x] * (1 + s0) * q / (q + s0))  # fmt: skip

        return [eq("e_cdr", dom, cdr), eq("e_scale", dom, scale),
                eq("e_qof", dom, qof), eq("e_cv", dom, cv), eq("e_acm", dom, acm),
                eq("e_mcm", dom, mcm), eq("e_entry", dom, entry),
                eq("e_oscale", dom, oscale)]  # fmt: skip
