"""MANAGE's old and new capital (GAMS's ``vintages on``): the second production tree
and the capital market.

With one capital, ``ManageCapital`` and ``ManageFactorSupply`` write its market: one
stock, one rent, free to move between activities. With two, an activity keeps last
year's capital less depreciation (``oldCap``), and only the new one is shared out. The
production tree is then written twice, with the same prices of goods and factors and
different elasticities (the old capital substitutes less).

``new_tree`` is the tree of the new capital, ``xfacNew``, ``pxfacNew``...
``ManageVintages`` writes (``data/manage/gams/inc/model.inc``):

- ``e_pxfacNewLeaf``: a good or a factor costs the same in the two trees (GAMS reads the
  old one's price in both, ``fpIdent``, so it has no such row);
- ``e_lambdaxfacNew`` (:1428), the productivity shifter of the new tree, equal to the
  old one's shifters with its own ``chixFacV``;
- ``e_trentKaps`` (:2942): the capital in use, old and new, is the stock: ``trent``, the
  rent of new capital;
- ``e_xpOld`` (:2959): the old capital in use is ``rrat`` of what there is;
- ``e_pk`` (:2972): that share falls with the rent of old capital relative to new,
  ``rrat = (pk/trent)^p_invElas``;
- ``e_rrat1`` (:2978), the demand for capital over the old one, and ``e_rrat`` (:2984):
  all the old capital is used when the
  activity needs at least that much, ``rrat = min(1, demand/oldCap)``, and then the rent
  is the same for both; an activity that shrinks uses part of it and no new capital.
  GAMS writes it as an inequality in its MCP form and as ``ncpVUpow(rrat1, 1, 1e-7)`` in
  its CNS form. Here it is that function of the MCP form's ratio, with none of the
  small constants of ``rrat1``, which leave the new capital of an activity that shrinks
  below zero;
- ``e_atCapVint`` (:2911), ``e_pfmSupCap`` (:3022) and ``e_xfacFpCap`` (:3031): the
  capital each owner supplies and each activity uses, and its average price.

``oldCap`` is a fixed variable, moved each year by ``steps`` (GAMS's e_oldCap has no
row when the model is not forward looking), as are the shares of the old tree
(``alphaUpdate``): last year's new capital joins the old one (iterloop.inc:215-255).
"""

from __future__ import annotations

from typing import Any

import numpy as np
from pydantic import Field

from equilibria.blocks._levels import LevelBlock, eq
from equilibria.blocks.base import Block
from equilibria.blocks.production import CESTree
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.templates.manage.blocks._cells import declare, factor_use
from equilibria.templates.manage.blocks.production import FREE
from equilibria.templates.manage.calibration import Calibration
from equilibria.templates.manage.intrinsics import ncp_vu_pow_expr

VINTAGE_FAMILIES: tuple[str, ...] = (
    "e_xfacNew", "e_pxfacNew", "e_pxfacIndNew", "e_pxfacNewLeaf", "e_lambdaxfacNew",
    "e_trentKaps", "e_xpOld", "e_pk", "e_rrat1", "e_rrat", "e_atCapVint",
    "e_pfmSupCap", "e_xfacFpCap",
)  # fmt: skip
#: The rows of the market of one capital, which these replace.
ONE_CAPITAL_FAMILIES = frozenset({"e_trent", "e_atCap"})

SUM_INST = "sumInst"
# the constants of e_rrat1 and e_rrat (model.inc:2979, 2988)
USE_SHIFT, STOCK_SHIFT, RRAT_MU = 5e-11, 1e-10, 1e-7


def new_tree(**inputs: Any) -> CESTree:
    """The production tree of the new capital."""
    return CESTree(
        name="NewCapitalTree",
        quantity="xfacNew",
        price="pxfacNew",
        index_price="pxfacIndNew",
        shifter="lambdaxfacNew",
        node_set="fpNest",
        parent_set="fpPar",
        owner_set="a",
        alpha="p_alphaXfacNew",
        sigma="p_sigmaXFacNew",
        additive="isAdditiveCes",
        top="fpTop",
        lower=FREE,
        **inputs,
    )


class ManageVintages(LevelBlock):
    """The market of old and new capital."""

    name: str = Field(default="ManageVintages")

    def model_post_init(self, __context: Any) -> None:
        self.required_sets = [
            "fpNest", "fpPar", "a", "aagr", "actFp", "fmAll", "actFmp", "instTot",
        ]  # fmt: skip
        self.uses = [
            "xfac", "pxfac", "xfacNew", "pxfacNew", "lambdaxfacNew", "pxfac_preTax",
            "xfmSup", "pfmSup", "xfmSupUpdateFac", "kaps", "trent", "trentAvg",
            "lambdaxfac", "chixFacV",
        ]  # fmt: skip

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        el = {s: set_manager.get(s).elements for s in self.required_sets}
        pos = {s: {e: k for k, e in enumerate(v)} for s, v in el.items()}
        for var in ("oldCap", "rrat", "rrat1"):
            declare(self, variables, var, ("a",), (len(el["a"]),))
        declare(self, variables, "chixFacVNew", (), ())

        def members(name: str, *sets: str) -> set[tuple[str, ...]]:
            return {
                tuple(el[s][i] for s, i in zip(sets, at, strict=True))
                for at in zip(*np.nonzero(self.value(name)), strict=True)
            }

        flag = members("flagXfac", "fpNest", "a")
        alpha = self.value("p_alphaXfacNew")
        is_parent = {
            (el["fpPar"][j], el["a"][k])
            for j, k in zip(*np.nonzero(alpha.sum(axis=0)), strict=True)
        }
        leaves = flag - is_parent
        free_lambda = members("lambdaxfac_free", "fpNest", "a")
        (cap,) = [c for (c,) in members("cap", "fpNest")]
        elastic = dict(zip(el["a"], self.value("p_invElas"), strict=True))
        x_t0 = self.value("xfmSup_t0")  # (fmAll, actFmp, instTot)
        kaps_t0 = float(self.value("kaps_t0"))
        users = [a for a in el["a"] if (cap, a) in flag]
        use = factor_use(self)

        def x0(node: str, i: str) -> float:
            at = pos["fmAll"][node], pos["actFmp"][cap], pos["instTot"][i]
            return float(x_t0[at])

        def leaf_price(m: Any, idx: tuple[str, ...]) -> Any:
            return m.pxfacNew[idx] == m.pxfac[idx] if idx in leaves else None

        def shifter(m: Any, idx: tuple[str, ...]) -> Any:
            if idx not in free_lambda:
                return None
            return m.lambdaxfacNew[idx] * m.chixFacV == (
                m.lambdaxfac[idx] * m.chixFacVNew
            )

        def trent_kaps(m: Any, idx: tuple[str, ...]) -> Any:
            return m.kaps == sum(use(m, cap, a) for a in users)

        def of_user(rule: Any) -> Any:
            return lambda m, idx: rule(m, idx[0]) if idx[0] in users else None

        def xp_old(m: Any, a: str) -> Any:
            return m.xfac[cap, a] == m.oldCap[a] * m.rrat[a]

        def pk(m: Any, a: str) -> Any:
            return m.rrat[a] == (m.pxfac_preTax[cap, a] / m.trent) ** elastic[a]

        def rrat1(m: Any, a: str) -> Any:
            return m.rrat1[a] == (use(m, cap, a) + 2 * USE_SHIFT) / (
                m.oldCap[a] + STOCK_SHIFT
            )

        def rrat(m: Any, a: str) -> Any:
            needed = use(m, cap, a) / m.oldCap[a]
            return m.rrat[a] == ncp_vu_pow_expr(needed, 1, RRAT_MU)

        def at_cap(m: Any, idx: tuple[str, ...]) -> Any:
            f, i = idx
            if f != cap or x0(cap, i) == 0:
                return None
            supply = m.xfmSupUpdateFac[cap, i] * m.xfmSup[cap, cap, i]
            return m.kaps / kaps_t0 == supply / x0(cap, i)

        def average_price(m: Any, idx: tuple[str, ...]) -> Any:
            f, i = idx
            if f != cap or x0(cap, i) == 0:
                return None
            return m.trentAvg == m.pfmSup[cap, cap, i]

        def xfac_fp_cap(m: Any, a: str) -> Any:
            if a not in pos["fmAll"] or x0(a, SUM_INST) == 0:
                return None
            return use(m, cap, a) == m.xfmSup[a, cap, SUM_INST]

        return [
            eq("e_pxfacNewLeaf", ("fpNest", "a"), leaf_price),
            eq("e_lambdaxfacNew", ("fpNest", "a"), shifter),
            eq("e_trentKaps", (), trent_kaps),
            eq("e_xpOld", ("a",), of_user(xp_old)),
            eq("e_pk", ("a",), of_user(pk)),
            eq("e_rrat1", ("a",), of_user(rrat1)),
            eq("e_rrat", ("a",), of_user(rrat)),
            eq("e_atCapVint", ("fmAll", "instTot"), at_cap),
            eq("e_pfmSupCap", ("fmAll", "instTot"), average_price),
            eq("e_xfacFpCap", ("a",), of_user(xfac_fp_cap)),
        ]


def vintage_group(cal: Calibration) -> tuple[Block, ...]:
    """The blocks of old and new capital; none with one capital."""
    if not cal.vintages:
        return ()
    inputs = cal.block_inputs()
    values, start = inputs["values"], inputs["start"]
    return (
        new_tree(values=values, start=start),
        ManageVintages(values=values, start=start),
    )
