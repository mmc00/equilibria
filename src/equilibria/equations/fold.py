"""From the formula of one cell to the formula of every cell.

One cell gives ``xs[USA,mfg] = x[USA,aAGR,mfg] + x[USA,aMFG,mfg]``. The terms that differ
only in their labels become a sum, and the labels of the cell become the equation's letters:
``xs[r,i] = sum over a of x[r,a,i]``. It is exact only when no two sets share a label and
every sum runs over its whole set, which is what a sample base is made for.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from functools import reduce
from typing import Any

from equilibria.equations.tree import (
    Bound,
    Const,
    EquationError,
    Formula,
    Index,
    Members,
    Op,
    Ref,
    Sum,
    Tree,
)

Sets = Mapping[str, Sequence[str]]


@dataclass(frozen=True)
class _Cell:
    """Where a formula is read. ``limits`` gives the array that says which labels of a set a
    sum covers, for the sums that do not cover all of it."""

    labels: Mapping[str, str]
    sets: Sets
    limits: Mapping[str, str]
    members: Members | None
    products: bool


def generalize(
    formula: Formula,
    cell: Mapping[str, str],
    sets: Sets,
    limits: Mapping[str, str] | None = None,
    members: Members | None = None,
    products: bool = False,
) -> Formula:
    """The formula of all cells, from the one of ``cell`` (letter to label).

    A sum over a set of ``limits`` covers the cells that ``members`` gives for its array, and
    only over such a set can a product be read (``Π``), or over a whole one with
    ``products``: two factors alike are not always one."""
    here = _Cell(cell, sets, limits or {}, members, products)

    def side(tree: Tree) -> Tree:
        return map_index(_fold(tree, here), lambda i: _letter(i, cell))

    return Formula(side(formula.lhs), side(formula.rhs))


def map_index(tree: Tree, change: Callable[[Index], Index]) -> Tree:
    """The same tree with ``change`` applied to every index, in the order they are read."""
    if isinstance(tree, Ref):
        return replace(tree, index=tuple(change(i) for i in tree.index))
    if isinstance(tree, Op):
        return replace(tree, args=tuple(map_index(a, change) for a in tree.args))
    if isinstance(tree, Sum):
        return replace(tree, body=map_index(tree.body, change))
    return tree


def _letter(index: Index, cell: Mapping[str, str]) -> Index:
    if index.label is None:
        return index
    if cell.get(index.set) == index.label:
        return Index(index.set, None, index.set)
    for letter, label in cell.items():
        if label == index.label:
            return Index(index.set, None, letter)
    return index


def _fold(tree: Tree, here: _Cell) -> Tree:
    if not isinstance(tree, Op):
        return tree
    if tree.kind == "add" or (tree.kind == "mul" and (here.limits or here.products)):
        alike: dict[Tree, list[Tree]] = {}
        for term in _terms(tree, tree.kind):
            folded = _fold(term, here)
            shape = map_index(folded, lambda i: Index(i.set, None, i.letter))
            alike.setdefault(shape, []).append(folded)
        if tree.kind == "add":
            groups = [_sum(terms, here) for terms in alike.values()]
            return reduce(lambda a, b: Op("add", (a, b)), groups)
        if any(len(terms) > 1 and _is_product(terms, here) for terms in alike.values()):
            groups = [
                p
                for terms in alike.values()
                for p in (
                    [_sum(terms, here, True)] if _is_product(terms, here) else terms
                )
            ]
            return reduce(lambda a, b: Op("mul", (a, b)), groups)
    return replace(tree, args=tuple(_fold(a, here) for a in tree.args))


def _terms(tree: Tree, kind: str) -> list[Tree]:
    if isinstance(tree, Op) and tree.kind == kind:
        return [*_terms(tree.args[0], kind), *_terms(tree.args[1], kind)]
    return [tree]


def _is_product(terms: list[Tree], here: _Cell) -> bool:
    """Are the factors ``terms`` one for each cell a limited index covers?"""
    if len(terms) < 2:
        return False
    try:
        _sum(terms, here, True)
    except EquationError:
        return False
    return True


def _indices(tree: Tree) -> list[Index]:
    found: list[Index] = []

    def note(i: Index) -> Index:
        found.append(i)
        return i

    map_index(tree, note)
    return found


def _bound(tree: Tree) -> set[str]:
    if isinstance(tree, Sum):
        return {b.letter for b in tree.over} | _bound(tree.body)
    if isinstance(tree, Op):
        return set().union(*(_bound(a) for a in tree.args))
    return set()


def _sum(terms: list[Tree], here: _Cell, product: bool = False) -> Tree:
    """One sum, or one product, from terms of the same shape."""
    first = terms[0]
    if len(terms) == 1:
        return first
    if all(t == first for t in terms) and not product:
        return Op("mul", (Const(float(len(terms))), first))
    columns = list(zip(*(_indices(t) for t in terms), strict=True))
    used = set(here.labels) | _bound(first)
    over: dict[tuple[Any, ...], Bound] = {}
    at: dict[int, Bound] = {}
    for n, column in enumerate(columns):
        labels = tuple(i.label for i in column)
        if len(set(labels)) == 1:
            continue
        if labels not in over:
            name, where = _set_of(labels, column[0].set, first, here)
            if product and where is None and not here.products:
                raise EquationError(f"{_text(first)}: a product over all of {name}")
            letter = name
            while letter in used:
                letter += "'"
            used = used | {letter}
            over[labels] = Bound(letter, name, where)
        at[n] = over[labels]
    size = 1
    for labels in over:
        size *= len(set(labels))
    if size != len(terms) or len(set(zip(*over, strict=True))) != size:
        names = ", ".join(b.set for b in over.values())
        raise EquationError(
            f"{_text(first)}: {len(terms)} terms are not a full sum over {names}"
        )
    position = iter(range(len(columns)))

    def bind(i: Index) -> Index:
        n = next(position)
        return Index(i.set, None, at[n].letter) if n in at else i

    return Sum(tuple(over.values()), map_index(first, bind), product)


def _set_of(
    labels: tuple[Any, ...], declared: str, term: Tree, here: _Cell
) -> tuple[str, str | None]:
    """The set a sum runs over, and the array that limits it: the declared set, or the one
    its labels make exactly."""
    found, sets = set(labels), here.sets
    where = here.limits.get(declared)
    if where is not None and here.members is not None:
        cells = set(here.members(where, declared, here.labels))
        if cells != found:
            raise EquationError(
                f"{_text(term)}: the sum covers {_list(found)}, and {where} has "
                f"{_list(cells)}"
            )
        return declared, where
    for name in (declared, *sets):
        if name in sets and set(sets[name]) == found:
            return name, None
    raise EquationError(
        f"{_text(term)}: the sum covers {_list(found)}, not all of {declared}"
    )


def _list(labels: set[Any]) -> str:
    return ", ".join(sorted(map(str, labels)))


def _text(tree: Tree) -> str:
    if isinstance(tree, Ref):
        return f"{tree.name}[{','.join(i.letter or str(i.label) for i in tree.index)}]"
    if isinstance(tree, Sum):
        return f"sum({_text(tree.body)})"
    if isinstance(tree, Op):
        return f"{tree.kind}({', '.join(_text(a) for a in tree.args)})"
    return f"{tree.value:g}"
