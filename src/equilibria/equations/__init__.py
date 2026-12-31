"""The equations a model solves, written as formulas (MAR-329).

    from equilibria import equations

    equations.show("gtap7:production")

The formulas come from the block's own code, and ``tests/equations`` proves that each one
gives the value of the model's equation. The names are not in the list of names that do not
change (``docs/site/guide/stable_names.md``).
"""

from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from equilibria.equations.latex import to_latex
from equilibria.equations.names import CHOICES
from equilibria.equations.tree import EquationError, Formula
from equilibria.equations.view import EquationsView, ShownEquation

__all__ = ["EquationError", "EquationsView", "ShownEquation", "show"]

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


def _find(what: str) -> tuple[Any, str]:
    """The module of a model and the block or equation, from ``"gtap7:production"``."""
    model, _, block = what.partition(":")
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
