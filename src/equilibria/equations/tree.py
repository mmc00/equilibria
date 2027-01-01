"""The formula tree: what an equation says, apart from how it is printed or solved."""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


class EquationError(ValueError):
    """An equation that cannot be described, translated or written."""


@dataclass(frozen=True)
class Index:
    """One index of a name: a ``label`` (``"USA"``) or, in a general formula, a ``letter``.

    ``set`` is the set the name declares in that position (``aa`` for ``pa[r,i,aa]``)."""

    set: str
    label: str | None = None
    letter: str | None = None


@dataclass(frozen=True)
class Const:
    value: float


@dataclass(frozen=True)
class Ref:
    name: str
    index: tuple[Index, ...]


@dataclass(frozen=True)
class Op:
    """``add sub mul div pow`` (two arguments) or ``neg abs log exp sqrt`` (one)."""

    kind: str
    args: tuple[Tree, ...]


@dataclass(frozen=True)
class Bound:
    """The index of a sum. It covers its whole ``set``, or only the cells that are not zero
    in the array ``where``."""

    letter: str
    set: str
    where: str | None = None


@dataclass(frozen=True)
class Sum:
    over: tuple[Bound, ...]
    body: Tree
    product: bool = False


Tree = Const | Ref | Op | Sum


@dataclass(frozen=True)
class Formula:
    lhs: Tree
    rhs: Tree


def refs(tree: Tree) -> list[Ref]:
    """Every name in ``tree``, in the order it is read."""
    if isinstance(tree, Ref):
        return [tree]
    if isinstance(tree, Op):
        return [r for a in tree.args for r in refs(a)]
    if isinstance(tree, Sum):
        return refs(tree.body)
    return []


Look = Callable[[str, tuple[str, ...]], float]
# (the array, the set, the label of each letter) -> the labels a sum covers there
Members = Callable[[str, str, Mapping[str, str]], Sequence[str]]

BINARY: dict[str, Callable[[float, float], float]] = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "pow": math.pow,  # an error, not a complex number, for (-1) ** 0.5
}
UNARY: dict[str, Callable[[float], float]] = {
    "neg": lambda a: -a,
    "abs": abs,
    "log": math.log,
    "exp": math.exp,
    "sqrt": math.sqrt,
}


def evaluate(
    tree: Tree,
    cell: Mapping[str, str],
    look: Look,
    sets: Mapping[str, Sequence[str]],
    members: Members | None = None,
) -> float:
    """The value of ``tree`` in one cell: ``cell`` gives the label of each letter,
    ``look(name, labels)`` the value of each name, and ``members(where, set, cell)`` the
    labels of a sum that does not cover its whole set."""
    if isinstance(tree, Const):
        return tree.value
    if isinstance(tree, Ref):
        labels = tuple(
            cell[i.letter] if i.letter is not None else str(i.label) for i in tree.index
        )
        return look(tree.name, labels)
    if isinstance(tree, Sum):
        letters = [b.letter for b in tree.over]
        labels = [_covered(b, cell, sets, members) for b in tree.over]
        return (math.prod if tree.product else math.fsum)(
            evaluate(
                tree.body,
                {**cell, **dict(zip(letters, combo, strict=True))},
                look,
                sets,
                members,
            )
            for combo in itertools.product(*labels)
        )
    args = [evaluate(a, cell, look, sets, members) for a in tree.args]
    if len(args) == 2:
        return BINARY[tree.kind](*args)
    return UNARY[tree.kind](*args)


def _covered(
    bound: Bound,
    cell: Mapping[str, str],
    sets: Mapping[str, Sequence[str]],
    members: Members | None,
) -> Sequence[str]:
    if bound.where is None:
        return sets[bound.set]
    if members is None:
        raise EquationError(
            f"the sum over {bound.set} needs the cells of {bound.where}"
        )
    return members(bound.where, bound.set, cell)
