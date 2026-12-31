"""The part each name plays in an equation, so that two models can be compared.

``va`` in GTAP v7 and ``xfac`` in MANAGE are both the quantity of an input. One file per
model says the part of each name and of each equation (``maps/roles_<model>.yaml``), and one
shared file the symbol of each part (``maps/roles.yaml``). The names of a ``CESTree`` are
chosen by whoever writes the model, so their parts come from the fields of the block.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

import yaml

from equilibria.blocks.production import CESTree
from equilibria.equations.latex import Symbol
from equilibria.equations.tree import (
    EquationError,
    Formula,
    Index,
    Op,
    Ref,
    Sum,
    Tree,
    refs,
)

OWN = "own"
DEMAND, PRICE = "demand for an input", "price of a nest"
_MAPS = Path(__file__).with_name("maps")


@dataclass(frozen=True)
class By:
    """The input or nest that an index gives, by the set the name declares there."""

    set: str


Node = str | By | None


@dataclass(frozen=True)
class NameRole:
    """What a name is, of which input or nest (``node``), and under which nest. A share
    ``of_total`` is divided by the sum of those of its nest."""

    role: str
    node: Node = None
    under: Node = None
    of_total: bool = False


@dataclass(frozen=True)
class EquationRole:
    """What an equation says, of which input or nest, and under which nest."""

    role: str
    node: Node = None
    under: Node = None


@dataclass(frozen=True)
class TreeSets:
    """The sets of a ``CESTree``, and its shifter: the one of a nest enters only at the top."""

    node: str
    parent: str
    shifter: str | None
    owner: str | None = None

    @property
    def letters(self) -> tuple[str, str]:
        """The letters of the input and of the nest, not the one of the owner."""
        return (
            "n" if self.owner == "c" else "c",
            "q" if self.owner == "p" else "p",
        )


@cache
def meanings() -> dict[str, tuple[str, str]]:
    """The symbol of each part, and what it is."""
    data = yaml.safe_load((_MAPS / "roles.yaml").read_text(encoding="utf-8"))
    return {role: (str(symbol), str(says)) for role, (symbol, says) in data.items()}


_AS_TEXT = {
    r"\alpha": "α", r"\sigma": "σ", r"\lambda": "λ", r"\Pi": "Π", r"\tau": "τ",
    r"p^{\tau}": "p^τ",
}  # fmt: skip


def plain(role: str) -> str:
    """The symbol of a part, as text."""
    symbol = meanings()[role][0]
    return _AS_TEXT.get(symbol, symbol)


@dataclass(frozen=True)
class Roles:
    names: Mapping[str, NameRole]
    equations: Mapping[str, EquationRole]
    elsewhere: Mapping[str, str] = field(default_factory=dict)
    nests: Mapping[str, Sequence[str]] = field(default_factory=dict)
    top: str | None = None
    tree: TreeSets | None = None

    @classmethod
    def load(cls, model: str) -> Roles:
        path = _MAPS / f"roles_{model}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        roles = cls(
            {n: NameRole(**_nodes(row)) for n, row in data["names"].items()},
            {n: EquationRole(**_nodes(row)) for n, row in data["equations"].items()},
            data.get("elsewhere") or {},
            data.get("nests") or {},
            data.get("top"),
        )
        if model != "manage":
            return roles
        from equilibria.templates.manage.blocks.production import production_tree

        tree = cls.of_tree(production_tree())
        return replace(
            roles,
            names={**tree.names, **roles.names},
            equations={**tree.equations, **roles.equations},
            tree=tree.tree,
        )

    @classmethod
    def of_tree(cls, tree: CESTree) -> Roles:
        node, parent = By(tree.node_set), By(tree.parent_set or tree.node_set)
        names = {
            tree.quantity: NameRole("quantity", node),
            tree.price: NameRole("price", node),
            tree.alpha: NameRole("share", node, parent),
            tree.sigma: NameRole("elasticity", parent),
        }
        if tree.shifter is not None:
            names[tree.shifter] = NameRole("productivity", node)
        start = f"e_{tree.prefix}"
        equations = {
            f"{start}{tree.quantity}": EquationRole(DEMAND, node, parent),
            f"{start}{tree.price}": EquationRole(PRICE, parent),
        }
        if tree.index_price is not None:
            names[tree.index_price] = NameRole("additive_price", parent)
            equations[f"{start}{tree.index_price}"] = EquationRole(
                "price of a nest that keeps the volumes", parent
            )
        sets = TreeSets(node.set, parent.set, tree.shifter, tree.owner_set)
        return cls(names, equations, tree=sets)

    # --- the letters of a tree ---

    def letters(self, equation: str) -> dict[str, str]:
        """The letters of a tree in ``equation``, as ``c`` (the input) and ``p`` (the nest),
        or others if the owner has one of these."""
        if self.tree is None:
            return {}
        node, parent = self.tree.node, self.tree.parent
        inner, outer = self.tree.letters
        if node != parent:
            return {node: inner, parent: outer}
        if self.equations[equation].role == DEMAND:
            return {node: inner, node + "'": outer}
        return {node: outer, node + "'": inner}

    # --- the common symbols ---

    def symbolize(self, equation: str, formula: Formula) -> Formula:
        """``formula`` with the symbol of each part, and each nest as the first index."""
        letters = self.letters(equation)

        def new(tree: Tree) -> Tree:
            if isinstance(tree, Op):
                return replace(tree, args=tuple(new(a) for a in tree.args))
            if isinstance(tree, Sum):
                over = tuple(
                    replace(b, letter=letters.get(b.letter, b.letter))
                    for b in tree.over
                )
                return replace(tree, over=over, body=new(tree.body))
            if not isinstance(tree, Ref):
                return tree
            index = tuple(
                replace(i, letter=letters.get(i.letter, i.letter)) if i.letter else i
                for i in tree.index
            )
            part = self.names.get(tree.name)
            if part is None or part.role == OWN:
                return replace(tree, index=index)
            nodes, rest = _split(part, index, tree.name)
            return Ref(Symbol(meanings()[part.role][0]), (*nodes, *rest))

        return Formula(new(formula.lhs), new(formula.rhs))

    def word(self, equation: str, name: str) -> str:
        """A name or a letter of the code as the reader sees it."""
        part = self.names.get(name)
        if part is not None and part.role != OWN:
            return plain(part.role)
        return self.letters(equation).get(name, name)

    def say(self, equation: str, text: str) -> str:
        """A note about ``equation``, with the symbols in the place of the names."""
        return re.sub(
            r"[A-Za-z_]\w*'?", lambda found: self.word(equation, found.group()), text
        )

    def one_cell(self, equation: str, formula: Formula) -> bool:
        """Is each index that is not a nest the one of the equation? It is not if it is a
        label, or if one name has a letter the unknown of the equation does not."""
        per_name = [
            {(i.letter, i.label) for i in _split(part, r.index, r.name)[1]}
            for r in refs(formula.lhs) + refs(formula.rhs)
            if (part := self.names.get(r.name)) is not None and part.role != OWN
        ]
        return all(x == per_name[0] for x in per_name) and all(
            label is None for _, label in per_name[0]
        )

    def abstract(self, equation: str, formula: Formula) -> Formula:
        """``formula`` with the part of each name and only the indices that are a nest: what
        two models have in common. The shifter of a nest of a tree is ``top_productivity``."""
        letters = self.letters(equation)

        def new(tree: Tree) -> Tree:
            if isinstance(tree, Op):
                return replace(tree, args=tuple(new(a) for a in tree.args))
            if isinstance(tree, Sum):
                return replace(tree, body=new(tree.body))
            if not isinstance(tree, Ref):
                return tree
            part = self.names.get(tree.name, NameRole(OWN))
            if part.role == OWN:
                raise EquationError(f"{tree.name} is only in its model")
            nodes, _ = _split(part, tree.index, tree.name)
            role = "share_of_total" if part.of_total else part.role
            if self.tree is not None and tree.name == self.tree.shifter:
                if letters.get(str(nodes[0].letter)) == self.tree.letters[1]:
                    role = "top_productivity"
            return Ref(role, nodes)

        return Formula(new(formula.lhs), new(formula.rhs))


def _nodes(row: Mapping[str, Any]) -> dict[str, Any]:
    return {k: By(v["by"]) if isinstance(v, Mapping) else v for k, v in row.items()}


def _split(
    part: NameRole, index: Sequence[Index], name: str
) -> tuple[tuple[Index, ...], list[Index]]:
    """The indices that are a nest, first, and the rest."""
    nodes, rest = [], list(index)
    for node in (part.node, part.under):
        if isinstance(node, str):
            nodes.append(Index("nest", node))
        elif isinstance(node, By):
            at = next((i for i in rest if i.set == node.set), None)
            if at is None:
                # GTAP declares pa over every agent; the letter says which index it is
                at = next((i for i in rest if i.letter == node.set), None)
            if at is None:
                raise EquationError(f"{name} has no index over {node.set}")
            rest.remove(at)
            nodes.append(at)
    return tuple(nodes), rest
