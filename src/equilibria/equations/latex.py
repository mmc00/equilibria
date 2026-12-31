"""A formula as LaTeX (the part of it that KaTeX also reads)."""

from __future__ import annotations

from equilibria.equations.tree import Const, Formula, Index, Op, Ref, Sum, Tree

_ESCAPES = {c: "\\" + c for c in "_%&#${}"} | {
    "\\": r"\textbackslash{}",
    "~": r"\textasciitilde{}",
    "^": r"\textasciicircum{}",
}
_SUM, _PRODUCT, _POWER = 1, 2, 3  # how tightly the place around a tree binds


class Symbol(str):
    """A name that is already LaTeX (``\\alpha``), not a name of the code."""


def escape(text: str) -> str:
    """``text`` with the characters LaTeX keeps for itself written out."""
    return "".join(_ESCAPES.get(c, c) for c in text)


def code_symbol(name: str) -> str:
    return rf"\mathit{{{escape(name)}}}"


def to_latex(formula: Formula) -> str:
    return f"{_tex(formula.lhs)} = {_tex(formula.rhs)}"


def _paren(text: str) -> str:
    return rf"\left({text}\right)"


def _index(i: Index) -> str:
    if i.letter is None:
        return rf"\text{{{escape(str(i.label))}}}"
    return _letter(i.letter)


def _letter(name: str) -> str:
    """``r`` and ``r'`` as they are, and ``fpNest`` as one word."""
    word = name.rstrip("'")
    return name if len(word) == 1 else code_symbol(word) + name[len(word) :]


def _number(x: float) -> str:
    mantissa, _, exponent = f"{x:.6g}".partition("e")
    if not exponent:
        return mantissa
    power = f"10^{{{int(exponent)}}}"
    return power if mantissa == "1" else rf"{mantissa} \times {power}"


def _ends_in_sum(tree: Tree) -> bool:
    """Would a term written after ``tree`` look as if it were inside its sum?"""
    if isinstance(tree, Op) and tree.kind in ("add", "sub"):
        return _ends_in_sum(tree.args[1])
    return isinstance(tree, Sum)


def _tex(tree: Tree, around: int = 0) -> str:
    if isinstance(tree, Const):
        text = _number(tree.value)
        loose = tree.value < 0 and around > 0
        return _paren(text) if loose else text
    if isinstance(tree, Ref):
        below = ",".join(_index(i) for i in tree.index)
        name = tree.name
        text = str(name) if isinstance(name, Symbol) else code_symbol(name)
        return text + (f"_{{{below}}}" if below else "")
    if isinstance(tree, Sum):
        letters = ",".join(_letter(b.letter) for b in tree.over)
        sign = r"\prod" if tree.product else r"\sum"
        text = rf"{sign}_{{{letters}}} {_tex(tree.body, _PRODUCT)}"
        return _paren(text) if around >= _PRODUCT else text
    return _operation(tree, around)


def _operation(tree: Op, around: int) -> str:
    kind, args = tree.kind, tree.args
    if kind in ("add", "sub"):
        left = _tex(args[0])
        if _ends_in_sum(args[0]):
            left = _paren(left)
        sign = "+" if kind == "add" else "-"
        text = f"{left} {sign} {_tex(args[1], _PRODUCT if kind == 'sub' else _SUM)}"
        return _paren(text) if around >= _PRODUCT else text
    if kind == "mul":
        text = rf"{_tex(args[0], _PRODUCT)}\, {_tex(args[1], _PRODUCT)}"
        return _paren(text) if around >= _POWER else text
    if kind == "div":
        text = rf"\frac{{{_tex(args[0])}}}{{{_tex(args[1])}}}"
        return _paren(text) if around >= _POWER else text
    if kind == "pow":
        base = _tex(args[0], _POWER)
        if isinstance(args[0], Ref):
            base = f"{{{base}}}"
        text = f"{base}^{{{_tex(args[1])}}}"
        return _paren(text) if around >= _POWER else text
    if kind == "neg":
        text = f"-{_tex(args[0], _PRODUCT)}"
        return _paren(text) if around > 0 else text
    if kind == "sqrt":
        return rf"\sqrt{{{_tex(args[0])}}}"
    if kind == "abs":
        return rf"\left|{_tex(args[0])}\right|"
    return rf"\{kind}{_paren(_tex(args[0]))}"
