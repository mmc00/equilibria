"""Two models side by side: which equations pair, and what differs in each pair."""

from __future__ import annotations

import math
from collections import defaultdict
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from typing import Any

import numpy as np

from equilibria.equations.latex import to_latex
from equilibria.equations.roles import (
    DEMAND,
    OWN,
    PRICE,
    By,
    EquationRole,
    Node,
    Roles,
    meanings,
    plain,
)
from equilibria.equations.tree import (
    Const,
    EquationError,
    Formula,
    Index,
    Op,
    Ref,
    Sum,
    Tree,
    evaluate,
    refs,
)

OTHER_FORM = "another functional form"
NOTHING = "no difference"
Described = tuple[Roles, str, Formula]  # the roles of its model, its name, its formula


@dataclass(frozen=True)
class Item:
    """One equation of a side: where it comes from and its first formula."""

    label: str  # the model, as the reader sees it
    where: str  # "gtap7", or the name of a tree
    module: Any
    roles: Roles
    name: str
    formula: Formula

    @property
    def described(self) -> Described:
        return self.roles, self.name, self.formula

    @property
    def role(self) -> str:
        return self.roles.equations[self.name].role


def matches(left: Item, right: Item) -> bool:
    """The same part, and not about two inputs that have different names."""
    if left.role != right.role:
        return False
    return about_the_same(
        left.roles.equations[left.name], right.roles.equations[right.name]
    )


def about_the_same(a: EquationRole, b: EquationRole) -> bool:
    """Not about two inputs, or under two nests, that have different names."""
    return all(
        not (isinstance(x, str) and isinstance(y, str)) or x == y
        for x, y in ((a.node, b.node), (a.under, b.under))
    )


# --- the differences ---------------------------------------------------------------------


def differences(left: Item, right: Item, names: str = "symbols") -> list[str]:
    """What differs, in fixed phrases, the left side first. With ``names="code"`` they use
    the letters and names of each code, which are the ones the reader sees."""
    if _printed(left) == _printed(right) and _same_kinds(left, right):
        return [NOTHING]
    sides = ((left, right), (right, left))
    terms = [
        f"term {t} only in {one.label}"
        for one, other in sides
        for t in _terms(one, other, names)
    ]
    same = [] if terms else _same_or_not(left, right, names)
    out = []
    extra = [
        [
            _shown_letters(one, names).get(x, x)
            for x in sorted(_letters(one, one=True) - _letters(other, one=False))
        ]
        for one, other in sides
    ]
    if [len(x) for x in extra] == [1, 1] and not terms and OTHER_FORM not in same:
        # the formulas agree, so it is one index with two letters
        (a,), (b,) = extra
        out.append(f"index {a} in {left.label} is {b} in {right.label}")
        extra = [[], []]
    for (one, other), alone in zip(sides, extra, strict=True):
        out += [f"index {x} only in {one.label}" for x in alone]
        if _sums(one) and not _sums(other):
            shown = _shown_letters(one, names)
            out += [
                f"sum over {shown.get(x, x)} only in {one.label}"
                for x in sorted(_sums(one))
            ]
    return out + _kind_phrases(left, right, names) + terms + same or [NOTHING]


def _same_or_not(left: Item, right: Item, names: str) -> list[str]:
    """Is it the same equation, and what has to hold for that?"""
    sides = left.described, right.described
    said = "same equation"
    if not same_solution(*sides, add_up=False):
        for item in (left, right):
            if _only_the_nest_shifter(item, right if item is left else left):
                (shifter,) = _kinds_of(item, "productivity")
                symbol = shifter if names == "code" else plain("productivity")
                return [f"{symbol} of the nest only in {item.label}"]
        if not same_solution(*sides):
            return [OTHER_FORM]
        said += " if the shares of a nest add up to 1"
    if _left_side(left) != _left_side(right):
        said += ", solved for another term"
    return [] if said == "same equation" else [said]


def _only_the_nest_shifter(one: Item, other: Item) -> bool:
    """Is the productivity of the nest, which only ``one`` has, all that differs?"""
    trees = one.roles.tree, other.roles.tree
    if None in trees or one.role not in (DEMAND, PRICE):
        return False
    has, has_not = (
        any(
            r.name == "top_productivity"
            for r in _all(i.roles.abstract(i.name, i.formula))
        )
        for i in (one, other)
    )
    return (
        has
        and not has_not
        and same_solution(one.described, other.described, nest_shifter=False)
    )


def _kinds_of(item: Item, role: str) -> list[str]:
    names = dict.fromkeys(r.name for r in _all(item.formula))
    return [n for n in names if not _own(item, n) and item.roles.names[n].role == role]


def _printed(item: Item) -> str:
    return to_latex(_symbols(item))


def _same_kinds(left: Item, right: Item) -> bool:
    one, two = (
        {role: set(kinds) for role, kinds in _kinds(i).items()} for i in (left, right)
    )
    return one == two


def _shown_letters(item: Item, names: str) -> dict[str, str]:
    """The letter the reader sees for each common one."""
    if names != "code":
        return {}
    return {new: old for old, new in item.roles.letters(item.name).items()}


def _symbols(item: Item) -> Formula:
    return item.roles.symbolize(item.name, item.formula)


def _all(formula: Formula) -> list[Ref]:
    return refs(formula.lhs) + refs(formula.rhs)


def _letters(item: Item, *, one: bool) -> set[str]:
    """The letters of the equation. With ``one``, only those that are not a nest: GTAP
    writes the nest in the name and a tree in an index, and that is not a difference."""
    found = set()
    for before, after in zip(_all(item.formula), _all(_symbols(item)), strict=True):
        part = item.roles.names.get(before.name)
        nests = (
            0 if part is None else (part.node is not None) + (part.under is not None)
        )
        skip = nests if one else 0
        found |= {str(i.letter) for i in after.index[skip:] if i.letter}
    bound = {b.letter for s in _sum_nodes(_symbols(item)) for b in s.over}
    nest = _nest_letters(item)
    # c and p of a tree are any input and any nest, not a set the other model may have
    generic = set(item.roles.letters(item.name).values())
    return found - bound - (nest if one else generic)


def _nest_letters(item: Item) -> set[str]:
    """The letters that are an input or a nest in this equation."""
    found = set()
    for before, after in zip(_all(item.formula), _all(_symbols(item)), strict=True):
        part = item.roles.names.get(before.name)
        for n, node in (
            enumerate(x for x in (part.node, part.under) if x is not None)
            if part
            else ()
        ):
            if isinstance(node, By):
                found.add(str(after.index[n].letter))
    return found


def _sum_nodes(formula: Formula) -> Iterator[Sum]:
    def walk(tree: Tree) -> Iterator[Sum]:
        if isinstance(tree, Sum):
            yield tree
            yield from walk(tree.body)
        elif isinstance(tree, Op):
            for a in tree.args:
                yield from walk(a)

    yield from walk(formula.lhs)
    yield from walk(formula.rhs)


def _sums(item: Item) -> set[str]:
    """The letters of the sums of the parts both models have."""
    return {
        b.letter
        for s in _sum_nodes(_symbols(item))
        if any(not _own(item, r.name) for r in refs(_code_body(item, s)))
        for b in s.over
    }


def _code_body(item: Item, wanted: Sum) -> Tree:
    """The sum of the code that became ``wanted``."""
    pairs = zip(_sum_nodes(item.formula), _sum_nodes(_symbols(item)), strict=True)
    return next(
        code.body for code, symbol in pairs if symbol is wanted or symbol == wanted
    )


def _own(item: Item, name: str) -> bool:
    part = item.roles.names.get(name)
    return part is None or part.role == OWN


def _kinds(item: Item) -> dict[str, dict[str, list[str]]]:
    """For each part, which of its names are variables and which are parameters."""
    variables = item.module.variables()
    found: dict[str, dict[str, list[str]]] = {}
    for name in dict.fromkeys(r.name for r in _all(item.formula)):
        if not _own(item, name):
            kind = "variable" if name in variables else "parameter"
            role = item.roles.names[name].role
            found.setdefault(role, {}).setdefault(kind, []).append(name)
    return found


def _kind_phrases(left: Item, right: Item, names: str) -> list[str]:
    """The parts that are a variable in one model and a parameter in the other. If only some
    names of a part are, it says which."""
    kinds, out = (_kinds(left), _kinds(right)), []
    for role in kinds[0]:
        a, b = kinds[0][role], kinds[1].get(role)
        if b is None or set(a) == set(b):
            continue
        # the kind that only one side has
        one, other = next(
            (x, y) for x in a for y in b if x != y and (x not in b or y not in a)
        )
        sides = ((a, one, left), (b, other, right))
        if names == "code":
            out.append(
                " and ".join(
                    f"{', '.join(mine[kind])} is a {kind} in {item.label}"
                    for mine, kind, item in sides
                )
            )
            continue
        said = []
        for mine, kind, item in sides:
            some = f" ({', '.join(mine[kind])})" if len(mine) > 1 else ""
            said.append(f"a {kind} in {item.label}{some}")
        out.append(f"{plain(role)} is {said[0]} and {said[1]}")
    return out


def _terms(one: Item, other: Item, names: str) -> list[str]:
    """The addends of ``one`` made only of names ``other`` has no part for."""
    theirs = {
        other.roles.names[r.name].role
        for r in _all(other.formula)
        if not _own(other, r.name)
    }
    mine = {r.name for r in _all(other.formula)} if one.where == other.where else set()

    def alone(name: str) -> bool:
        if name in mine:
            return False
        return _own(one, name) or one.roles.names[name].role not in theirs

    def shown(name: str) -> str:
        if names == "code" or _own(one, name):
            return name
        return plain(one.roles.names[name].role)

    found: dict[str, None] = {}

    def walk(tree: Tree) -> None:
        if isinstance(tree, (Const, Ref)):
            if isinstance(tree, Ref) and alone(tree.name):
                found[shown(tree.name)] = None
            return
        inside = list(dict.fromkeys(r.name for r in refs(tree)))
        sum_of = isinstance(tree, Op) and tree.kind in ("add", "sub")
        if inside and all(map(alone, inside)) and not sum_of:
            found["·".join(map(shown, inside))] = None
        elif isinstance(tree, Sum):
            walk(tree.body)
        else:
            for a in tree.args:
                walk(a)

    walk(one.formula.lhs)
    walk(one.formula.rhs)
    return list(found)


def _left_side(item: Item) -> Tree:
    """The left side with only the part of each name: what the equation is solved for."""

    def new(tree: Tree) -> Tree:
        if isinstance(tree, Ref):
            role = (
                tree.name if _own(item, tree.name) else item.roles.names[tree.name].role
            )
            return Ref(role, ())
        if isinstance(tree, Op):
            return Op(tree.kind, tuple(new(a) for a in tree.args))
        return Sum((), new(tree.body)) if isinstance(tree, Sum) else tree

    return new(item.formula.lhs)


# --- do two formulas have the same solution? ---------------------------------------------


class _Nests:
    """The input and the nest a pair is about, by the name one of the sides gives them."""

    def __init__(self, left: Described, right: Described) -> None:
        a, b = (roles.equations[name] for roles, name, _ in (left, right))
        named = next((r for r, _, _ in (left, right) if r.nests), None)
        nests = dict(named.nests) if named else {}
        self.top = named.top if named and named.top else "root"

        def pick(x: Node, y: Node, free: str) -> str:
            return next((v for v in (x, y) if isinstance(v, str)), free)

        if a.role == DEMAND:
            self.unknown = ("quantity", (pick(a.node, b.node, "one"),))
            self.nest = pick(a.under, b.under, self.top)
        else:
            self.nest = pick(a.node, b.node, self.top)
            self.unknown = ("price", (self.nest,))
        self.inputs = list(nests.get(self.nest, ["one", "two"]))


def _shape(side: Described) -> tuple[Tree, Tree]:
    """The formula with the part of each name and its nests by order of appearance, without
    the names of the sets."""
    roles, name, formula = side
    seen: dict[str, str] = {}

    def new(tree: Tree) -> Tree:
        if isinstance(tree, Ref):
            nodes = (str(i.letter or i.label) for i in tree.index)
            return Ref(
                tree.name,
                tuple(Index("nest", seen.setdefault(n, str(len(seen)))) for n in nodes),
            )
        if isinstance(tree, Op):
            return Op(tree.kind, tuple(new(a) for a in tree.args))
        return Sum((), new(tree.body), tree.product) if isinstance(tree, Sum) else tree

    abstract = roles.abstract(name, formula)
    return new(abstract.lhs), new(abstract.rhs)


def same_solution(
    left: Described,
    right: Described,
    *,
    add_up: bool = True,
    nest_shifter: bool = True,
) -> bool:
    """Do the two equations give the same number for what they determine, at random levels?
    With ``add_up`` the shares of a nest add up to 1; without ``nest_shifter`` the
    productivity of the nest is 1.

    Only for the demand for an input and the price of a nest; another equation is the same
    only if its formulas are the same, whatever each model calls its names and sets."""
    parts = [roles.equations[name].role for roles, name, _ in (left, right)]
    if parts not in ([DEMAND, DEMAND], [PRICE, PRICE]):
        try:
            return _shape(left) == _shape(right)
        except EquationError:  # a name that is only in its model
            printed = [to_latex(r.symbolize(name, f)) for r, name, f in (left, right)]
            return printed[0] == printed[1]
    nests = _Nests(left, right)
    try:
        if not all(roles.one_cell(name, f) for roles, name, f in (left, right)):
            return False
        formulas = [roles.abstract(name, f) for roles, name, f in (left, right)]
        for seed in range(5):
            one, two = (
                _solve(f, d, nests, _levels(seed, nests, add_up, nest_shifter))
                for f, d in zip(formulas, (left, right), strict=True)
            )
            if one is None or two is None or not math.isclose(one, two, rel_tol=1e-9):
                return False
    except (ArithmeticError, ValueError):  # it has no solution, or a name is alone
        return False
    return True


def _solve(
    formula: Formula, side: Described, nests: _Nests, values: Any
) -> float | None:
    """What ``formula`` gives for the unknown, found by bisection, or None."""
    roles, name, _ = side
    demand = roles.equations[name].role == DEMAND
    # one cell: each letter is the input or the nest it stands for
    here = nests.unknown[1][0] if demand else nests.nest
    cell: dict[str, str] = defaultdict(lambda: here)
    covered = [nests.nest] if demand else nests.inputs

    class Everywhere(dict):
        def __missing__(self, _key: str) -> Sequence[str]:
            return covered

    def excess(x: float) -> float:
        def look(role: str, nodes: tuple[str, ...]) -> float:
            if (role, nodes) == nests.unknown:
                return x
            if role == "top_productivity":
                role = "productivity"
                if nodes[0] != nests.top:
                    return 1.0
            return values(role, nodes)

        sides = (
            evaluate(s, cell, look, Everywhere(), lambda *_: covered)
            for s in (formula.lhs, formula.rhs)
        )
        return next(sides) - next(sides)

    low, high = 1e-4, 1e4
    at_low, at_high = excess(low), excess(high)
    if at_low == 0 or at_high == 0 or (at_low > 0) == (at_high > 0):
        return None
    for _ in range(200):
        middle = math.sqrt(low * high)
        if (excess(middle) > 0) == (at_low > 0):
            low = middle
        else:
            high = middle
    return low


def _levels(seed: int, nests: _Nests, add_up: bool, nest_shifter: bool) -> Any:
    """A random number for each part of each input. With ``add_up`` the shares of a nest
    add up to 1: GTAP v7 writes the second one as 1 minus the first."""

    @cache
    def value(role: str, nodes: tuple[str, ...]) -> float:
        if role == "productivity" and nodes == (nests.nest,) and not nest_shifter:
            return 1.0
        rng = np.random.default_rng([seed, *f"{role}{nodes}".encode()])
        if role == "elasticity":
            return float(rng.uniform(0.2, 0.8))
        if role not in ("share", "share_of_total"):
            return float(rng.uniform(0.6, 1.6))
        weights = {
            n: float(np.random.default_rng([seed, *f"share{n}".encode()]).uniform(1, 3))
            for n in {*nests.inputs, nodes[0]}
        }
        total = 0.8 if role == "share" and not add_up else 1.0
        return total * weights[nodes[0]] / math.fsum(weights.values())

    return value


def symbols_used(
    items: Mapping[str, Sequence[Item]],
) -> list[tuple[str, str, dict[str, str]]]:
    """Each symbol, what it is, and its names in each side."""
    names: dict[str, dict[str, dict[str, None]]] = {}
    for side, equations in items.items():
        for item in equations:
            for r in _all(item.formula):
                if not _own(item, r.name):
                    role = item.roles.names[r.name].role
                    names.setdefault(role, {}).setdefault(side, {})[r.name] = None
    return [
        (symbol, says, {s: ", ".join(names[role].get(s, {})) for s in items})
        for role, (symbol, says) in meanings().items()
        if role in names
    ]


def check_sides(left: Sequence[Item], right: Sequence[Item]) -> None:
    if not left or not right:
        raise EquationError("there is nothing to compare: one of the sides is empty")
