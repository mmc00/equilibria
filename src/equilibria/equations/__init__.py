"""The equations a model solves, written as formulas (MAR-329).

    from equilibria import equations

    equations.show("gtap7:production")

The formulas come from the block's own code, and ``tests/equations`` proves that each one
gives the value of the model's equation. The names are not in the list of names that do not
change (``docs/site/guide/stable_names.md``).
"""

from __future__ import annotations

from typing import Any

from equilibria.equations.latex import to_latex
from equilibria.equations.models import gtap7
from equilibria.equations.names import CHOICES, Translation, originals
from equilibria.equations.tree import EquationError
from equilibria.equations.view import EquationsView, ShownEquation

__all__ = ["EquationError", "EquationsView", "ShownEquation", "show"]

_MODELS = {"gtap7": gtap7}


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
    model, _, block = what.partition(":")
    module = _MODELS.get(model)
    if module is None or block not in module.BLOCKS | module.EQUATIONS:
        blocks, single = (
            ", ".join(
                f"{m}:{x}" for m, mod in _MODELS.items() for x in getattr(mod, kind)
            )
            for kind in ("BLOCKS", "EQUATIONS")
        )
        raise EquationError(
            f"there is no block or equation {what!r}; the blocks are: {blocks}; "
            f"the equations are: {single}"
        )
    if names not in CHOICES:
        raise EquationError(
            f"names={names!r}: it has to be one of {', '.join(CHOICES)}"
        )
    if cases not in ("ordinary", "all"):
        raise EquationError(f"cases={cases!r}: it has to be one of ordinary, all")
    translation = None if names == "code" else Translation.load(model, names)

    forms = {c: module.describe(block, c, closure) for c in module.cases(closure)}
    said = originals(model)
    equations = []
    for name, formula in forms["ordinary"].items():
        others = {c: f[name] for c, f in forms.items() if f[name] != formula}
        shown = [formula, *(others.values() if cases == "all" else ())]
        missing: dict[str, None] = {}
        latex = {}
        for key, form in {"": formula, **others}.items():
            new, stay = (
                (form, []) if translation is None else translation.translate(form)
            )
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
    title = f"{module.TITLE}: {block}"
    return EquationsView(title, equations, all_cases=cases == "all")
