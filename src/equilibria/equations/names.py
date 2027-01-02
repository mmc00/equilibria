"""The names of the original model, put in the place of the names of the code."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import yaml

from equilibria import compare
from equilibria.compare.names import load_names
from equilibria.equations.tree import (
    Const,
    EquationError,
    Formula,
    Index,
    Op,
    Ref,
    Sum,
    Tree,
    refs,
)

CHOICES = ("code", "gams", "gempack")
_ONE = Const(1.0)
# what the describer names itself (models/gtap7.py): explained in the notes
_OURS = frozenset({"w", "w1", "w2", "c"})


@dataclass(frozen=True)
class Row:
    """How one name of the code is written: ``target``, and its ``form`` (``name``,
    ``minus`` for ``-target``, ``inverse`` for ``1/target``, ``one_plus`` when ``1 + name``
    is ``target``). ``target`` is None when the original has no such name.

    ``by_label`` gives the name for one label of an index, which the name then replaces
    (``pa[r,i,hhd]`` is ``PPA[r,i]``), and ``fixed`` the indices only the original has
    (``xcshr[r,i]`` is ``xcshr[r,i,hhd]``). ``order`` gives the position here of each index
    of the original (``import_source_share[r,i,rp]`` is ``amw[rp,i,r]``)."""

    target: str | None
    form: str = "name"
    where: Mapping[str, str] = field(default_factory=dict)
    by_label: Mapping[str, str] = field(default_factory=dict)
    fixed: tuple[Index, ...] = ()
    order: tuple[int, ...] = ()


@dataclass(frozen=True)
class Translation:
    rows: Mapping[str, Row]

    @classmethod
    def load(cls, model: str, names: str) -> Translation:
        if names not in CHOICES[1:]:
            raise EquationError(f"names={names!r}: it has to be one of {_choices()}")
        path = Path(__file__).with_name("maps") / f"{model}.yaml"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
        if names == "gempack":
            return cls({code: _gempack(row) for code, row in data.items()})
        paired = load_names(model)
        rows = {}
        for code, row in data.items():
            entry = paired.lookup("equilibria", "var", code)
            known = entry.gams if entry is not None else None
            fixed = dict(entry.gams_fixed) if entry is not None else {}
            fixed = row.get("gams_fixed", fixed)
            rows[code] = Row(
                row.get("gams", known),
                fixed=tuple(Index(s, label) for s, label in fixed.items()),
                order=tuple(row.get("gams_order") or ()),
            )
        return cls(rows)

    def translate(self, formula: Formula) -> tuple[Formula, list[str]]:
        """``formula`` with the names of the original, and the names that stay. All of them
        stay where the original has one name for two of the formula, as it would say
        ``xa = xa``."""
        missing: dict[str, None] = {}
        new = Formula(
            self._tree(formula.lhs, missing), self._tree(formula.rhs, missing)
        )
        before, after = (
            dict.fromkeys(r.name for side in (f.lhs, f.rhs) for r in refs(side))
            for f in (formula, new)
        )
        if len(after) < len(before):  # the original has one name for two (xaa and xc)
            return formula, [n for n in before if n not in _OURS]
        return new, [n for n in missing if n not in _OURS]

    def _tree(self, tree: Tree, missing: dict[str, None]) -> Tree:
        if isinstance(tree, Ref):
            return self._name(tree, missing)
        if isinstance(tree, Sum):
            return replace(tree, body=self._tree(tree.body, missing))
        if isinstance(tree, Op):
            power = self._power(tree)
            if power is not None:
                return power
            return _signs(
                replace(tree, args=tuple(self._tree(a, missing) for a in tree.args))
            )
        return tree

    def _power(self, tree: Op) -> Tree | None:
        """``1 + prdtx_rai`` is ``TO``, the power of the tax."""
        if tree.kind != "add" or _ONE not in tree.args:
            return None
        other = tree.args[1] if tree.args[0] == _ONE else tree.args[0]
        if not isinstance(other, Ref):
            return None
        row = self.rows.get(other.name)
        if row is None or row.target is None or row.form != "one_plus":
            return None
        return replace(other, name=row.target)

    def _name(self, ref: Ref, missing: dict[str, None]) -> Tree:
        row = self.rows.get(ref.name)
        for n, i in enumerate(ref.index):
            if row is not None and i.label in row.by_label:
                rest = (*ref.index[:n], *ref.index[n + 1 :])
                return Ref(row.by_label[str(i.label)], rest)
        holds = row is not None and all(
            row.where.get(i.set, i.letter) == i.letter for i in ref.index
        )
        if row is None or row.target is None or not holds:
            missing[ref.name] = None
            return ref
        index = tuple(ref.index[n] for n in row.order) or ref.index
        new = replace(ref, name=row.target, index=(*index, *row.fixed))
        if row.form == "minus":
            return Op("neg", (new,))
        if row.form == "inverse":
            return Op("div", (_ONE, new))
        if row.form == "one_plus":
            return Op("sub", (new, _ONE))
        return new


def originals(model: str) -> dict[str, tuple[str, str]]:
    """What each equation says and its name in the originals, from the correspondence of
    MAR-294 (``compare/maps/<model>_corong.yaml``) and from ``equations`` of our map."""
    path = Path(compare.__file__).with_name("maps") / f"{model}_corong.yaml"
    rows = yaml.safe_load(path.read_text(encoding="utf-8"))["equations"]
    out: dict[str, tuple[str, str]] = {}
    for row in rows:
        name = row.get("equilibria")
        if isinstance(name, str) and name not in out:
            known = [f"TABLO {row['tablo']}"]
            if row.get("gams"):
                known.append(f"GAMS {row['gams']}")
            said = str(row.get("desc") or "")
            out[name] = (said[:1].upper() + said[1:], ", ".join(known))
    path = Path(__file__).with_name("maps") / f"{model}.yaml"
    ours = yaml.safe_load(path.read_text(encoding="utf-8")).get("equations") or {}
    paired = load_names(model)
    for name, said in ours.items():
        tablo = [r["tablo"] for r in rows if name in _list(r.get("equilibria"))]
        gams = [e.gams for e in paired.lookup_all("equilibria", "eq", name) if e.gams]
        sources = (("TABLO", tablo), ("GAMS", gams))
        known = [f"{who} {_and([*dict.fromkeys(x)])}" for who, x in sources if x]
        out[name] = (said, ", ".join(known))
    return out


def _and(names: list[str]) -> str:
    return " and ".join([", ".join(names[:-1]), names[-1]] if names[1:] else names)


def _list(names: Any) -> list[Any]:
    return names if isinstance(names, list) else [names]


def _choices() -> str:
    return ", ".join(CHOICES)


def _signs(tree: Op) -> Op:
    """``a + (-b)`` as ``a - b``, and ``a - (-b)`` as ``a + b``."""
    if tree.kind in ("add", "sub"):
        left, right = tree.args
        if isinstance(right, Op) and right.kind == "neg":
            return Op("sub" if tree.kind == "add" else "add", (left, right.args[0]))
    return tree


def _gempack(row: Mapping[str, Any]) -> Row:
    name, where = row.get("gempack"), row.get("where") or {}
    if name is None:
        return Row(None)
    if isinstance(name, Mapping):
        return Row(name["one_plus"], "one_plus", where)
    if name.startswith("-"):
        return Row(name[1:], "minus", where)
    if name.startswith("1/"):
        return Row(name[2:], "inverse", where)
    return Row(name, "name", where, row.get("by_label") or {})
