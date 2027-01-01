"""MANAGE: its production, which is a CES tree and the rows around it."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from functools import cache
from typing import Any

import numpy as np

from equilibria.blocks._levels import LevelBlock
from equilibria.blocks.production import CESTree
from equilibria.core.sets import Set
from equilibria.core.symbolic_equations import SymbolicEquation
from equilibria.equations.fold import generalize
from equilibria.equations.models import ces_tree
from equilibria.equations.models.levels import gap, random_levels
from equilibria.equations.named import DescribingModel
from equilibria.equations.tree import EquationError, Formula, evaluate, refs
from equilibria.model import Model
from equilibria.templates.manage.blocks import PRODUCTION_FAMILIES
from equilibria.templates.manage.blocks.production import (
    ManageProduction,
    production_tree,
)
from equilibria.templates.manage.calibration import calibrate
from equilibria.templates.manage.data import MANAGEData
from equilibria.templates.manage.template import MANAGE

TITLE = "MANAGE"
BLOCKS: dict[str, tuple[str, ...]] = {"production": PRODUCTION_FAMILIES}
EQUATIONS: dict[str, tuple[str, ...]] = {n: (n,) for n in PRODUCTION_FAMILIES}
CASES = ces_tree.CASES

_TREE = production_tree()
_TREE_ROWS = ("e_xfac", "e_pxfac", "e_pxfacInd")
# What each equation says, from the declarations of model.inc.
_SAYS = {
    "e_xfac": "Demand for an input under its nests",
    "e_pxfac": "Price of a nest",
    "e_pxfacInd": "Price of an additive nest that exhausts its value",
    "e_xap": "Demand for a commodity used as an input",
    "e_pap": "Price of a commodity used as an input",
    "e_lambdaxfac": "Factor augmenting technological change",
    "e_px": "Average unit cost",
    "e_pp": "Output price",
    "e_xpNew": "Output, from its top nest",
    "e_yieldLnd": "Yield per unit of land",
}
# The variables the rows read and other blocks declare, with their sets.
USED: dict[str, tuple[str, ...]] = {
    "xp": ("a",), "xs": ("i",), "paf": ("i", "aa"), "tPrd": ("a",), "tpsb": ("a",),
    "tPhn": ("a",), "tEmi": ("em", "aa"), "emical": (), "chiEmiXP": ("em", "a"),
    "chixFacL": (),
}  # fmt: skip
# The sums that do not cover their whole set, and the array that says which cells they have.
_LIMITS: dict[str, dict[str, str]] = {
    "e_px": {"fpNest": "fpTop"},
    "e_pp": {"em": "emiFlag"},
    "e_yieldLnd": {"i": "p_as", "fpNest": "actHa"},
}
# The factors of e_lambdaxfac that are only for some inputs: the arrays that flag them.
_ONLY_FOR: dict[str, tuple[str, ...]] = {
    "chixFacL": ("l",),
    "chixFacK": ("cap",),
    "chixFacKL": ("cap", "l"),
    "chixFacFP": ("fp",),
    "chixFacNRG": ("nrgFac",),
}
_NOTES: dict[str, list[str]] = {
    "e_xap": ["it is 0 when the commodity is not an input of the activity"],
    "e_lambdaxfac": [
        "aagr is the group of the activity a",
        "each factor in parentheses is only for some inputs: chixFacL for labor, "
        "chixFacK for capital, chixFacKL for both, chixFacFP for every factor and "
        "chixFacNRG for energy",
    ],
    "e_pap": ["fpNest is a commodity of the tree, not a nest"],
    "e_px": ["the sum covers the top nest"],
    "e_xpNew": [
        "fpPar is the top nest; the right side is 0 when the activity does not use it"
    ],
    "e_pp": ["the sum covers the emissions that come from the output of the activity"],
    "e_yieldLnd": [
        "the sum over i covers the goods the activity makes",
        "the sum over fpNest covers the land it uses",
    ],
}


def cases(closure: Any = None) -> list[str]:
    """The cases of the production tree. MANAGE's closure is in what is fixed, so it does
    not change an equation."""
    if closure is not None:
        raise EquationError(
            "a closure of MANAGE does not change its equations: leave closure out"
        )
    return ces_tree.cases(_TREE)


def notes(equation: str, forms: Sequence[Formula], closure: Any = None) -> list[str]:
    """What a reader needs beside the formulas of ``equation``."""
    del forms, closure
    if equation in _TREE_ROWS:
        return ces_tree.notes(_TREE, equation)
    return list(_NOTES.get(equation, []))


class _GamsNames:
    """The code has the names of GAMS. The levels of 2014 are the exception: GAMS reads them
    from the variable at its first year, and here each one is a parameter."""

    def translate(self, formula: Formula) -> tuple[Formula, list[str]]:
        names = dict.fromkeys(r.name for r in refs(formula.lhs) + refs(formula.rhs))
        return formula, [n for n in names if n.endswith("_t0")]


def translation(names: str) -> _GamsNames | None:
    """The names of the original, or None for the names of the code."""
    if names == "gempack":
        raise EquationError(f"{TITLE} has no GEMPACK original: use code or gams")
    return None if names == "code" else _GamsNames()


def originals() -> dict[str, tuple[str, str]]:
    """What each equation says, and its name in GAMS, which is the same."""
    return {n: (text, f"GAMS {n}") for n, text in _SAYS.items()}


@cache
def variables() -> frozenset[str]:
    """The names that are variables; the others are parameters."""
    return frozenset(sample().variable_manager.list_vars())


# --- describing --------------------------------------------------------------------------


class _Given(LevelBlock):
    """The variables the production reads from the rest of the model."""

    name: str = "Given"
    sizes: dict[str, int] = {}

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        for name, domains in USED.items():
            shape = tuple(self.sizes[d] for d in domains)
            self.var(variables, name, domains, shape)
        return []


def sample() -> Model:
    """Two nests over two commodities, with every condition of the rows on and another
    number in each cell. In real data many shifters are 0, and a wrong formula hides."""
    sets = {
        "fpNest": ["p1", "p2", "i1", "i2"], "fpPar": ["p1", "p2"], "a": ["o1", "o2"],
        "i": ["i1", "i2"], "aa": ["o1", "o2", "hhd"], "em": ["e1", "e2"], "aagr": ["g1"],
    }  # fmt: skip
    size = {k: len(v) for k, v in sets.items()}
    shape = {
        "flagXfac": ("fpNest", "a"), "aact": ("a",), "fpNestI": ("fpNest",),
        "fpTop": ("fpPar",), "l": ("fpNest",), "cap": ("fpNest",), "fp": ("fpNest",),
        "nrgFac": ("fpNest",), "actHa": ("fpNest",), "mapAagr": ("aagr", "a"),
        "emiFlag": ("em", "aa"), "sam": ("i", "a"), "lambdaxfac_free": ("fpNest", "a"),
        "p_rhoEmiXP": ("em", "a"), "p_as": ("a", "i"), "p_chiPA": ("i",),
        "p_phiEmiXP": ("em", "a"), "xfac_t0": ("fpNest", "a"), "xp_t0": ("a",),
        "p_alphaXfac": ("fpNest", "fpPar", "a"), "p_sigmaXFac": ("fpPar", "a"),
        "isAdditiveCes": ("fpPar",),
    }  # fmt: skip
    values = {n: np.ones([size[d] for d in dims]) for n, dims in shape.items()}
    rng = np.random.default_rng(1)
    for name in ("p_rhoEmiXP", "p_chiPA", "p_phiEmiXP", "xfac_t0", "xp_t0"):
        values[name] = rng.uniform(0.3, 0.9, values[name].shape)
    values["fpNestI"][:2] = 0  # the commodities, not the nests
    values["p_alphaXfac"][:2] = 0
    values["p_alphaXfac"][2:] = rng.uniform(0.2, 0.6, (2, 2, 2))
    values["p_sigmaXFac"] = rng.uniform(0.3, 0.8, (2, 2))
    values["isAdditiveCes"][0] = 0
    values["ifVint"] = np.array(0.0)  # one capital
    model = Model(name="sample")
    model.add_sets([Set(name=n, elements=e) for n, e in sets.items()])
    model.add_block(_Given(sizes=size))
    model.add_block(production_tree(values=values))
    model.add_block(ManageProduction(values=values))
    return model


class _Rows:
    """The rows of ``ManageProduction`` in a composed model: what each sum covers, and
    which cells have each factor."""

    def __init__(self, model: Any) -> None:
        manager = model.set_manager
        block = next(b for b in model.blocks if isinstance(b, ManageProduction))
        self.block = block
        self.sets = {
            n: list(manager.get(n).iter_elements()) for n in manager.list_sets()
        }
        self.group = {
            a: [
                g
                for n, g in enumerate(self.sets["aagr"])
                if block.value("mapAagr")[n, k]
            ]
            for k, a in enumerate(self.sets["a"])
        }

    def has(self, array: str, **labels: str) -> bool:
        at = tuple(self.sets[s].index(e) for s, e in labels.items())
        return bool(self.block.value(array)[at] != 0)

    def cell(self, name: str, cell: dict[str, str]) -> dict[str, str]:
        """``cell`` with the group of its activity, which e_lambdaxfac reads."""
        if name != "e_lambdaxfac":
            return cell
        groups = self.group[cell["a"]]
        if len(groups) != 1:
            raise EquationError(
                f"{name}: {cell['a']} is in {len(groups)} groups, not 1"
            )
        return cell | {"aagr": groups[0]}

    def members(self, where: str, over: str, cell: Mapping[str, str]) -> list[str]:
        a = cell["a"]
        if where == "p_as":
            return [i for i in self.sets[over] if self.has(where, a=a, i=i)]
        if where == "emiFlag":
            return [
                e
                for e in self.sets[over]
                if self.has(where, em=e, aa=a) and self.has("p_rhoEmiXP", em=e, a=a)
            ]
        inside = self.sets["fpPar"] if where == "fpTop" else self.sets["fpNest"]
        kind = "fpPar" if where == "fpTop" else "fpNest"
        return [
            n
            for n in inside
            if self.has(where, **{kind: n}) and self.has("flagXfac", fpNest=n, a=a)
        ]

    def absent(self, name: str, cell: Mapping[str, str]) -> bool:
        """Is the input of this row not used, so that its right side is 0?"""
        node = {"e_xap": "i", "e_xpNew": "fpPar"}.get(name)
        return node is not None and not self.has(
            "flagXfac", fpNest=cell[node], a=cell["a"]
        )

    def factor_enters(self, factor: str, cell: Mapping[str, str]) -> bool:
        return any(self.has(x, fpNest=cell["fpNest"]) for x in _ONLY_FOR[factor])


@cache
def _describe_rows() -> dict[str, Formula]:
    model = sample()
    rows, named = _Rows(model), DescribingModel.from_model(model)
    out: dict[str, Formula] = {}
    for name in PRODUCTION_FAMILIES:
        if name in _TREE_ROWS:
            continue
        equation, forms = model.equation_manager.get(name), set()
        for index in equation.get_indices(model.set_manager):
            row = equation.build_expression(named, index)
            if row is not None:
                cell = rows.cell(name, dict(zip(equation.domains, index, strict=True)))
                limits = _LIMITS.get(name)
                forms.add(generalize(row, cell, rows.sets, limits, rows.members))
        if len(forms) != 1:
            raise EquationError(f"{name}: it has {len(forms)} forms in the sample")
        out[name] = forms.pop()
    return out


@cache
def _describe(what: str, case: str) -> dict[str, Formula]:
    forms = ces_tree.describe(_TREE, case) | _describe_rows()
    return {n: forms[n] for n in (BLOCKS | EQUATIONS)[what] if n in forms}


def describe(
    what: str, case: str = "ordinary", closure: Any = None
) -> dict[str, Formula]:
    """The formula of each equation of a block, in the order the block writes them, or of
    one equation. e_pxfacInd is only for the additive cases."""
    cases(closure)
    return dict(_describe(what, case))


# --- the check --------------------------------------------------------------------------


def composed(data: MANAGEData) -> Model:
    """The whole model of ``data``, with its blocks."""
    return MANAGE().create_model(calibrate(data))


def check(
    what: str,
    data: MANAGEData | Model,
    closure: Any = None,
    replace_formulas: Mapping[str, Formula] | None = None,
) -> dict[str, float]:
    """The largest gap, per equation, between the printed formula and the block's equation,
    in every cell of ``data`` that has it, at random levels. ``data`` can be the model
    already ``composed``. ``replace_formulas`` puts another formula in the place of the
    printed one."""
    cases(closure)
    model = data if isinstance(data, Model) else composed(data)
    tree = next(
        b for b in model.blocks if isinstance(b, CESTree) and b.name == _TREE.name
    )
    rows = _Rows(model)
    if float(rows.block.value("ifVint")) != 0:
        raise EquationError(
            "the equations printed are those of one capital: with old and new capital "
            "(gha_gtap9_vintages) they have more terms, which are not printed yet"
        )
    wanted = (BLOCKS | EQUATIONS)[what]
    gaps = {}
    if set(wanted) & set(_TREE_ROWS):
        gaps = ces_tree.check(tree, model, replace_formulas)
    plain, named = random_levels(model)
    forms = _describe_rows() | dict(replace_formulas or {})
    for name in wanted:
        if name not in _TREE_ROWS:
            gaps[name] = _worst(name, forms[name], model, rows, plain, named)
    return {n: gaps[n] for n in wanted}


def _worst(
    name: str, formula: Formula, model: Any, rows: _Rows, plain: Any, named: Any
) -> float:
    equation, worst = model.equation_manager.get(name), None
    for index in equation.get_indices(model.set_manager):
        row = equation.build_expression(plain, index)
        if row is None:
            continue
        cell = rows.cell(name, dict(zip(equation.domains, index, strict=True)))

        def look(ref: str, labels: tuple[str, ...], cell: Any = cell) -> float:
            if name == "e_lambdaxfac" and ref in _ONLY_FOR:
                if not rows.factor_enters(ref, cell):
                    return 0.0
            view = getattr(named, ref)
            return float(view[labels] if labels else view)

        try:
            left = evaluate(formula.lhs, cell, look, rows.sets, rows.members)
            right = 0.0
            if not rows.absent(name, cell):
                right = evaluate(formula.rhs, cell, look, rows.sets, rows.members)
            worst = max(worst or 0.0, gap(left, right, row.evaluate()))
        except (
            ArithmeticError,
            ValueError,
            KeyError,
        ):  # KeyError: a cell the name lacks
            worst = math.inf
    if worst is None:
        raise EquationError(f"{name}: no cell of the data has it, nothing to check")
    return worst
