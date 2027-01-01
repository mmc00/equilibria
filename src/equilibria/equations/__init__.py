"""The equations a model solves, written as formulas (MAR-329).

    from equilibria import equations

    equations.show("gtap7:production")
    equations.compare("gtap7:production", "manage:production")

The formulas come from the block's own code, and ``tests/equations`` proves that each one
gives the value of the model's equation. The names are not in the list of names that do not
change (``docs/site/guide/stable_names.md``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import replace
from functools import partial
from importlib import import_module
from typing import Any

from equilibria.blocks.production import CESTree
from equilibria.equations.comparison_view import Alone, ComparisonView, Pair
from equilibria.equations.latex import to_latex
from equilibria.equations.models import ces_tree
from equilibria.equations.models.ces_tree import TreeModel
from equilibria.equations.names import CHOICES
from equilibria.equations.roles import Roles
from equilibria.equations.side_by_side import (
    Item,
    about_the_same,
    check_sides,
    differences,
    matches,
    symbols_used,
)
from equilibria.equations.tree import EquationError, Formula
from equilibria.equations.view import EquationsView, ShownEquation

__all__ = [
    "Alone",
    "ComparisonView",
    "EquationError",
    "EquationsView",
    "Pair",
    "ShownEquation",
    "compare",
    "show",
]

_MODELS = ("gtap7", "manage")  # one module each in equations/models


def show(
    what: str, *, names: str = "code", cases: str = "ordinary", closure: Any = None
) -> EquationsView:
    """The equations of a block (``"gtap7:production"``), or one of them (``"gtap7:eq_va"``),
    with the names of the code.

    ``names="gams"`` or ``names="gempack"`` writes them with the names of the original; a
    name it does not have stays as in the code, and ``untranslated`` lists it.

    An equation can have another form, for example with an elasticity equal to 1: the result
    says when, and ``cases="all"`` prints each one.
    ``closure`` picks the form another closure of the model gives; by default it is the
    model's default closure."""
    module, block = _find(what)
    if names not in CHOICES:
        raise EquationError(
            f"names={names!r}: it has to be one of {', '.join(CHOICES)}"
        )
    if cases not in ("ordinary", "all"):
        raise EquationError(f"cases={cases!r}: it has to be one of ordinary, all")
    translation = module.translation(names)

    def translate(formula: Formula) -> tuple[Formula, list[str]]:
        return (formula, []) if translation is None else translation.translate(formula)

    every = cases == "all"
    equations = _shown(module, block, translate, closure, every)
    return EquationsView(f"{module.TITLE}: {block}", equations, all_cases=every)


Side = str | CESTree | Sequence[str | CESTree]


def compare(left: Side, right: Side, *, names: str = "symbols") -> ComparisonView:
    """The equations of two models side by side, paired by what they say.

    A side is a block (``"gtap7:production"``), an equation (``"gtap7:eq_xfeq"``), a
    ``CESTree`` of your own, or a list of them. Both columns use the same symbols, listed in
    ``symbols``; ``names="code"`` leaves each model its own names.

    Each pair says what differs. An equation with no pair is at the end, with the place of
    its partner when the other model has one that was not asked for."""
    if names not in ("symbols", "code"):
        raise EquationError(f"names={names!r}: it has to be one of symbols, code")
    sides = _items(left), _items(right)
    check_sides(*sides)
    labels = [" and ".join(dict.fromkeys(i.label for i in side)) for side in sides]
    if labels[0] == labels[1]:
        labels = [f"{labels[0]} ({place})" for place in ("left", "right")]
        sides = tuple(
            [replace(i, label=label) for i in side]
            for side, label in zip(sides, labels, strict=True)
        )  # type: ignore[assignment]
    shown = [[_one(i, names) for i in side] for side in sides]
    pairs, paired = [], (set(), set())
    for n, a in enumerate(sides[0]):
        for m, b in enumerate(sides[1]):
            if matches(a, b):
                said = differences(a, b, names)
                pairs.append(Pair(a.role, shown[0][n], shown[1][m], said))
                paired[0].add(n)
                paired[1].add(m)
    order = list(dict.fromkeys(p.role for p in pairs))
    pairs.sort(key=lambda p: order.index(p.role))
    alone = [
        [
            Alone(shown[k][n], _partner(item, sides[1 - k]))
            for n, item in enumerate(side)
            if n not in paired[k]
        ]
        for k, side in enumerate(sides)
    ]
    legend = symbols_used(dict(zip(labels, sides, strict=True)))
    return ComparisonView(
        title=f"{labels[0]} and {labels[1]}",
        left=labels[0],
        right=labels[1],
        pairs=pairs,
        only_left=alone[0],
        only_right=alone[1],
        symbols=legend if names == "symbols" else [],
    )


def _items(side: Side) -> list[Item]:
    """The equations of a side, each one once."""
    out: dict[tuple[str, str], Item] = {}
    trees: dict[str, CESTree] = {}
    one = isinstance(side, (str, CESTree)) or not isinstance(side, Iterable)
    whats: list[Any] = [side] if one else list(side)
    if not all(isinstance(w, (str, CESTree)) for w in whats):
        raise EquationError(
            f"{side!r}: a side is a block, an equation, a CESTree or a list of them"
        )
    for what in whats:
        if isinstance(what, CESTree):
            if trees.setdefault(what.name, what) is not what:
                raise EquationError(
                    f"two trees are named {what.name}; give each one its own name"
                )
            module: Any = TreeModel(what)
            block, where, roles = "", what.name, Roles.of_tree(what)
        else:
            module, block = _find(what)
            where = what.partition(":")[0]
            roles = Roles.load(where)
        forms = [module.describe(block, c) for c in module.cases()]
        for name in max(forms, key=len):
            formula = next(f[name] for f in forms if name in f)
            item = Item(module.TITLE, where, module, roles, name, formula)
            out.setdefault((where, name), item)
    return list(out.values())


def _one(item: Item, names: str) -> ShownEquation:
    """An equation as ``show`` gives it, with the common symbols or its own names."""

    def translate(formula: Formula) -> tuple[Formula, list[str]]:
        if names == "code":
            return formula, []
        return item.roles.symbolize(item.name, formula), []

    (shown,) = [
        e for e in _shown(item.module, item.name, translate, None, False)
        if e.name == item.name
    ]  # fmt: skip
    if names == "code":
        return shown
    if isinstance(item.module, TreeModel):  # its names can be words of the note
        notes = ces_tree.notes(
            item.module.tree, item.name, partial(item.roles.word, item.name)
        )
    else:
        notes = [item.roles.say(item.name, n) for n in shown.notes]
    return replace(shown, notes=notes)


def _partner(item: Item, others: Sequence[Item]) -> str | None:
    """Where the other model has the partner of ``item``, if it was not asked for."""
    for where, roles in {o.where: o.roles for o in others}.items():
        said = roles.elsewhere.get(item.role)
        if said is not None:
            return said
        mine = item.roles.equations[item.name]
        found = [
            n
            for n, e in roles.equations.items()
            if e.role == item.role and about_the_same(mine, e)
        ]
        if found:
            return ", ".join(f"{where}:{n}" for n in found)
    return None


def _find(what: str) -> tuple[Any, str]:
    """The module of a model and the block or equation, from ``"gtap7:production"``."""
    model, _, block = str(what).partition(":")
    if model in _MODELS:
        module = _module(model)
        if block in module.BLOCKS or block in module.EQUATIONS:
            return module, block
    blocks, single = (
        ", ".join(f"{m}:{x}" for m in _MODELS for x in getattr(_module(m), kind))
        for kind in ("BLOCKS", "EQUATIONS")
    )
    raise EquationError(
        f"there is no block or equation {what!r}; the blocks are: {blocks}; "
        f"the equations are: {single}"
    )


def _module(model: str) -> Any:
    return import_module(f"equilibria.equations.models.{model}")


def _shown(
    module: Any,
    block: str,
    translate: Callable[[Formula], tuple[Formula, list[str]]],
    closure: Any,
    every_case: bool,
) -> list[ShownEquation]:
    """The equations of a block, each in its first form and with the others beside it."""
    forms = {c: module.describe(block, c, closure) for c in module.cases(closure)}
    said = module.originals()
    equations = []
    # an equation can exist only in some cases: the longest list has them all, in order
    for name in max(forms.values(), key=len):
        has = {c: f[name] for c, f in forms.items() if name in f}
        formula = next(iter(has.values()))
        others = {c: f for c, f in has.items() if f != formula}
        shown = [formula, *(others.values() if every_case else ())]
        missing: dict[str, None] = {}
        latex = {}
        for key, form in {"": formula, **others}.items():
            new, stay = translate(form)
            latex[key] = to_latex(new)
            if form in shown:
                missing.update(dict.fromkeys(stay))
        description, original = said.get(name, ("", ""))
        equations.append(
            ShownEquation(
                name=name,
                latex=latex.pop(""),
                cases={module.CASES[case]: text for case, text in latex.items()},
                notes=module.notes(name, shown, closure),
                untranslated=list(missing),
                description=description,
                original=original,
            )
        )
    return equations
