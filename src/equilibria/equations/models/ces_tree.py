"""Any nested CES written by ``CESTree``: its formulas, and the check of each one."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

import numpy as np

from equilibria.blocks.production import CESTree
from equilibria.core.sets import Set
from equilibria.equations.fold import generalize
from equilibria.equations.models.levels import gap, random_levels
from equilibria.equations.named import DescribingModel
from equilibria.equations.tree import (
    Const,
    EquationError,
    Formula,
    Op,
    Ref,
    Sum,
    Tree,
    evaluate,
)
from equilibria.model import Model

# The forms an equation can take, by the parent. The first is the one ``show`` prints.
CASES: dict[str, str] = {
    "ordinary": "",
    "zero": "elasticity equal to 0",
    "unit": "elasticity equal to 1",
    "additive": "an additive nest",
    "additive_zero": "an additive nest with elasticity equal to 0",
}
_ELASTICITY = {"zero": 0.0, "unit": 1.0, "additive_zero": 0.0}


def cases(tree: CESTree) -> list[str]:
    """The cases ``tree`` can have: the additive ones need the array that flags them."""
    return [c for c in CASES if tree.additive or not c.startswith("additive")]


def case_of(sigma: float, additive: bool) -> str:
    """The case of a parent."""
    if additive:
        return "additive_zero" if sigma == 0 else "additive"
    return "zero" if sigma == 0 else "unit" if sigma == 1 else "ordinary"


class Names:
    """The names a tree gives to its equations and letters."""

    def __init__(self, tree: CESTree) -> None:
        if tree.leaf_set is not None:
            raise EquationError(
                f"{tree.name}: a tree with leaves cannot be described yet"
            )
        if tree.share_shifter is not None:
            raise EquationError(
                f"{tree.name}: a tree whose shares move cannot be described yet"
            )
        self.parent_set = tree.parent_set or tree.node_set
        same = self.parent_set == tree.node_set
        # the letter of the parent in the demand and in the prices
        self.bound_parent = tree.node_set + "'" if same else self.parent_set
        self.demand = f"e_{tree.prefix}{tree.quantity}"
        self.dual = f"e_{tree.prefix}{tree.price}"
        self.exhaustion = f"e_{tree.prefix}{tree.index_price}"
        self.top_shifter = f"{tree.shifter}@top"


def sample(tree: CESTree, case: str) -> tuple[CESTree, Model]:
    """``tree`` with other values, and a small model with it: two parents and two children, each child under both
    parents, every parent of ``case`` and with its own shifter."""
    if case not in cases(tree):
        raise EquationError(f"there is no case {case!r}; the cases are: {cases(tree)}")
    names, rng = Names(tree), np.random.default_rng(1)
    parents, children, owners = ["p1", "p2"], ["c1", "c2"], ["o1", "o2"]
    nodes = [*parents, *children]
    above = nodes if names.parent_set == tree.node_set else parents
    alpha = np.zeros((len(nodes), len(above), len(owners)))
    alpha[2:, :2] = rng.uniform(0.2, 0.8, (2, 2, 2))
    alpha[2:, :2] /= alpha[2:, :2].sum(0)
    sigma = np.full((len(above), 2), _ELASTICITY.get(case, 0.5))
    if case not in _ELASTICITY:
        sigma *= rng.uniform(0.6, 1.1, sigma.shape)

    def order(array: np.ndarray) -> np.ndarray:
        return np.moveaxis(array, -1, 0) if tree.owner_first else array

    values = {tree.alpha: order(alpha), tree.sigma: order(sigma)}
    if tree.additive is not None:
        values[tree.additive] = np.full(len(above), float(case.startswith("additive")))
    if tree.top is not None:
        values[tree.top] = np.ones(len(above))
    model = Model(name="sample")
    for name, elements in {
        tree.node_set: nodes, names.parent_set: above, tree.owner_set: owners,
    }.items():  # fmt: skip
        model.add_sets([Set(name=name, elements=elements)])
    small = tree.model_copy(update={"values": values, "start": {}})
    model.add_block(small)
    return small, model


class Shares:
    """Which nodes are under which parents in a composed tree."""

    def __init__(self, tree: CESTree, model: Any) -> None:
        names = Names(tree)
        value = {
            n: np.asarray(model.parameter_manager.get(n).value, float)
            for n in (tree.alpha, tree.sigma)
        }
        if tree.owner_first:
            value = {n: np.moveaxis(v, 0, -1) for n, v in value.items()}
        sets = model.set_manager
        self.nodes, self.parents, self.owners = (
            list(sets.get(s).iter_elements())
            for s in (tree.node_set, names.parent_set, tree.owner_set)
        )
        self.owner_set, self.names, self.node_set = tree.owner_set, names, tree.node_set
        self.live = value[tree.alpha] != 0
        self.sigma = value[tree.sigma]
        flags = {
            n: np.zeros(len(self.parents), bool)
            if name is None
            else tree.value(name) != 0
            for n, name in (("additive", tree.additive), ("top", tree.top))
        }
        self.additive, self.top = flags["additive"], flags["top"]

    def parents_of(self, child: str, owner: str) -> list[str]:
        c, o = self.nodes.index(child), self.owners.index(owner)
        return [p for n, p in enumerate(self.parents) if self.live[c, n, o]]

    def children_of(self, parent: str, owner: str) -> list[str]:
        p, o = self.parents.index(parent), self.owners.index(owner)
        return [c for n, c in enumerate(self.nodes) if self.live[n, p, o]]

    def case(self, parent: str, owner: str) -> str:
        p, o = self.parents.index(parent), self.owners.index(owner)
        return case_of(float(self.sigma[p, o]), bool(self.additive[p]))

    def is_top(self, parent: str) -> bool:
        return bool(self.top[self.parents.index(parent)])

    def members(self, equation: str, cell: Mapping[str, str]) -> list[str]:
        """What the sum of ``equation`` covers in ``cell``: parents or children."""
        owner = cell[self.owner_set]
        if equation == self.names.demand:
            return self.parents_of(cell[self.node_set], owner)
        return self.children_of(cell[self.names.parent_set], owner)


def notes(tree: CESTree, equation: str, word: Callable[[str], str] = str) -> list[str]:
    """What a reader needs beside the formula of ``equation``. ``word`` writes each name and
    letter as the reader sees it."""
    names = Names(tree)
    top = "the shifter {} of a nest enters only if it is the top nest"
    shifts = [top.format(word(tree.shifter))] if tree.shifter and tree.top else []
    share = word(tree.alpha)
    if equation == names.demand:
        over = word(names.bound_parent)
        return [
            f"the sum over {over} covers the nests above the input, those with a share in "
            f"{share}",
            *shifts,
        ]
    over = word(tree.node_set + ("'" if names.parent_set == tree.node_set else ""))
    covers = (
        f"the sum over {over} covers the inputs of the nest, those with a share in "
        f"{share}"
    )
    if equation == names.exhaustion:
        return [covers, "it is written only for an additive nest"]
    return [covers, *shifts]


class TreeModel:
    """One ``CESTree`` seen as a model with a single block."""

    CASES = CASES

    def __init__(self, tree: CESTree) -> None:
        self.tree, self.TITLE, names = tree, tree.name, Names(tree)
        self._says = {
            names.demand: "Demand for an input under its nests",
            names.dual: "Price of a nest",
            names.exhaustion: "Price of an additive nest that exhausts its value",
        }

    def cases(self, closure: Any = None) -> list[str]:
        del closure
        return cases(self.tree)

    def describe(self, what: str, case: str, closure: Any = None) -> dict[str, Formula]:
        del what, closure
        return describe(self.tree, case)

    def notes(self, equation: str, forms: Any, closure: Any = None) -> list[str]:
        del forms, closure
        return notes(self.tree, equation)

    def originals(self) -> dict[str, tuple[str, str]]:
        return {n: (says, "") for n, says in self._says.items()}

    def variables(self) -> frozenset[str]:
        """The names that are variables; the others are parameters."""
        t = self.tree
        return frozenset(filter(None, (t.quantity, t.price, t.index_price, t.shifter)))


def limits(tree: CESTree, equation: str) -> dict[str, str]:
    """The set the sum of ``equation`` runs over, and the share that limits it."""
    names = Names(tree)
    over = names.parent_set if equation == names.demand else tree.node_set
    return {over: tree.alpha}


def describe(tree: CESTree, case: str) -> dict[str, Formula]:
    """The formula of each equation of ``tree`` for parents of ``case``, read on a small
    sample: the values of ``tree`` are not used."""
    tree, model = sample(tree, case)
    named, shares = DescribingModel.from_model(model), Shares(tree, model)
    sets = {n: getattr(named, n) for n in model.set_manager.list_sets()}
    manager = model.equation_manager
    out: dict[str, Formula] = {}
    for name in manager.list_equations():
        equation, forms = manager.get(name), set()
        for index in equation.get_indices(model.set_manager):
            cell = dict(zip(equation.domains, index, strict=True))
            row = equation.build_expression(named, index)
            if row is not None:

                def members(_where: str, _set: str, at: Any, name: str = name) -> Any:
                    return shares.members(name, at)

                forms.add(generalize(row, cell, sets, limits(tree, name), members))
        if len(forms) != 1:
            raise EquationError(f"{name}: it has {len(forms)} forms in the {case} case")
        out[name] = forms.pop()
    return out


class Check:
    """The formulas of a composed ``tree``, evaluated cell by cell with ``look``."""

    def __init__(
        self,
        tree: CESTree,
        model: Any,
        replace_formulas: Mapping[str, Formula] | None = None,
    ) -> None:
        self.tree, self.names, self.shares = tree, Names(tree), Shares(tree, model)
        self.forms = {
            c: describe(tree, c) | dict(replace_formulas or {}) for c in cases(tree)
        }
        sets = model.set_manager
        self.sets = {n: list(sets.get(n).iter_elements()) for n in sets.list_sets()}

    def sides(
        self, name: str, cell: Mapping[str, str], look: Any
    ) -> tuple[float, float]:
        """The two sides of the formula of ``name`` in ``cell``.

        The demand for a node adds the terms of its parents, each in the form of its case:
        the formula of a case, summed over the parents of that case."""
        owner = cell[self.shares.owner_set]
        if name != self.names.demand:
            parent = cell[self.names.parent_set]
            formula = self.forms[self.shares.case(parent, owner)][name]
            children = self.shares.children_of(parent, owner)
            return self._value(name, formula, cell, look, children)
        by_case: dict[str, list[str]] = {}
        for p in self.shares.parents_of(cell[self.shares.node_set], owner):
            by_case.setdefault(self.shares.case(p, owner), []).append(p)
        sides = [
            self._value(name, self.forms[case][name], cell, look, parents)
            for case, parents in by_case.items()
        ]
        return sides[0][0], math.fsum(right for _, right in sides)

    def _value(
        self,
        name: str,
        formula: Formula,
        cell: Mapping[str, str],
        look: Any,
        covered: Sequence[str],
    ) -> tuple[float, float]:
        demand = name == self.names.demand
        letter = self.names.bound_parent if demand else self.names.parent_set

        def value(ref: str, labels: tuple[str, ...]) -> float:
            if ref != self.names.top_shifter:
                return look(ref, labels)
            parent = labels[1] if self.tree.owner_first else labels[0]
            return (
                look(self.tree.shifter, labels) if self.shares.is_top(parent) else 1.0
            )

        def side(tree: Tree) -> float:
            marked = self._mark(tree, letter)
            return evaluate(marked, cell, value, self.sets, lambda *_: covered)

        return side(formula.lhs), side(formula.rhs)

    def _mark(self, tree: Tree, letter: str) -> Tree:
        """The shifter of the parent under its own name: it is 1 out of the top nest."""
        if isinstance(tree, Ref):
            parent = any(i.letter == letter for i in tree.index)
            if tree.name == self.tree.shifter and parent:
                return replace(tree, name=self.names.top_shifter)
            return tree
        if isinstance(tree, Op):
            return replace(tree, args=tuple(self._mark(a, letter) for a in tree.args))
        if isinstance(tree, Sum):
            return replace(tree, body=self._mark(tree.body, letter))
        assert isinstance(tree, Const)
        return tree


def check(
    tree: CESTree, model: Any, replace_formulas: Mapping[str, Formula] | None = None
) -> dict[str, float]:
    """The largest gap, per equation, between the printed formula and the equation ``tree``
    writes in ``model``, at random levels, in every cell."""
    formulas = Check(tree, model, replace_formulas)
    plain, named = random_levels(model)
    names = formulas.names
    gaps: dict[str, float] = {}
    for name in (names.demand, names.dual, names.exhaustion):
        if name not in model.equation_manager.list_equations():
            continue
        equation = model.equation_manager.get(name)
        worst = None
        for index in equation.get_indices(model.set_manager):
            row = equation.build_expression(plain, index)
            if row is None:
                continue
            cell = dict(zip(equation.domains, index, strict=True))
            try:
                sides = formulas.sides(
                    name, cell, lambda n, k: float(getattr(named, n)[k])
                )
                worst = max(worst or 0.0, gap(*sides, row.evaluate()))
            except (ArithmeticError, ValueError):
                worst = math.inf
        if worst is None:
            raise EquationError(f"{name}: no cell of the data has it, nothing to check")
        gaps[name] = worst
    return gaps
