"""From the formula of one cell to the formula of every cell.

One cell gives ``xs[USA,mfg] = x[USA,aAGR,mfg] + x[USA,aMFG,mfg]``. The terms that differ
only in their labels become a sum, and the labels of the cell become the equation's letters:
``xs[r,i] = sum over a of x[r,a,i]``. It is exact only when no two sets share a label and
every sum runs over its whole set, which is what a sample base is made for.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from typing import Any

from equilibria.equations.tree import (
    Bound,
    Const,
    EquationError,
    Formula,
    Index,
    Op,
    Ref,
    Sum,
    Tree,
)

Sets = Mapping[str, Sequence[str]]


def generalize(formula: Formula, cell: Mapping[str, str], sets: Sets) -> Formula:
    """The formula of all cells, from the one of ``cell`` (letter to label)."""

    def side(tree: Tree) -> Tree:
        return map_index(_fold(tree, set(cell), sets), lambda i: _letter(i, cell))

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


def _fold(tree: Tree, taken: set[str], sets: Sets) -> Tree:
    if not isinstance(tree, Op):
        return tree
    if tree.kind != "add":
        return replace(tree, args=tuple(_fold(a, taken, sets) for a in tree.args))
    alike: dict[Tree, list[Tree]] = {}
    for term in _terms(tree):
        folded = _fold(term, taken, sets)
        shape = map_index(folded, lambda i: Index(i.set, None, i.letter))
        alike.setdefault(shape, []).append(folded)
    groups = [_sum(terms, taken, sets) for terms in alike.values()]
    out = groups[0]
    for g in groups[1:]:
        out = Op("add", (out, g))
    return out


def _terms(tree: Tree) -> list[Tree]:
    if isinstance(tree, Op) and tree.kind == "add":
        return [*_terms(tree.args[0]), *_terms(tree.args[1])]
    return [tree]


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


def _sum(terms: list[Tree], taken: set[str], sets: Sets) -> Tree:
    """One sum from terms of the same shape."""
    first = terms[0]
    if len(terms) == 1:
        return first
    if all(t == first for t in terms):
        return Op("mul", (Const(float(len(terms))), first))
    columns = list(zip(*(_indices(t) for t in terms), strict=True))
    used = taken | _bound(first)
    over: dict[tuple[Any, ...], Bound] = {}
    at: dict[int, Bound] = {}
    for n, column in enumerate(columns):
        labels = tuple(i.label for i in column)
        if len(set(labels)) == 1:
            continue
        if labels not in over:
            name = _set_of(labels, column[0].set, first, sets)
            letter = name
            while letter in used:
                letter += "'"
            used = used | {letter}
            over[labels] = Bound(letter, name)
        at[n] = over[labels]
    size = 1
    for b in over.values():
        size *= len(sets[b.set])
    if size != len(terms) or len(set(zip(*over, strict=True))) != size:
        names = ", ".join(b.set for b in over.values())
        raise EquationError(
            f"{_text(first)}: {len(terms)} terms are not a full sum over {names}"
        )
    position = iter(range(len(columns)))

    def bind(i: Index) -> Index:
        n = next(position)
        return Index(i.set, None, at[n].letter) if n in at else i

    return Sum(tuple(over.values()), map_index(first, bind))


def _set_of(labels: tuple[Any, ...], declared: str, term: Tree, sets: Sets) -> str:
    """The set a sum runs over: the declared one, or the one its labels make exactly."""
    found = set(labels)
    for name in (declared, *sets):
        if name in sets and set(sets[name]) == found:
            return name
    raise EquationError(
        f"{_text(term)}: the sum covers {', '.join(sorted(map(str, found)))}, "
        f"not all of {declared}"
    )


def _text(tree: Tree) -> str:
    if isinstance(tree, Ref):
        return f"{tree.name}[{','.join(i.letter or str(i.label) for i in tree.index)}]"
    if isinstance(tree, Sum):
        return f"sum({_text(tree.body)})"
    if isinstance(tree, Op):
        return f"{tree.kind}({', '.join(_text(a) for a in tree.args)})"
    return f"{tree.value:g}"
