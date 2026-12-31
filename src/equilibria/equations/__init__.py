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
from equilibria.equations.tree import EquationError
from equilibria.equations.view import EquationsView, ShownEquation

__all__ = ["EquationError", "EquationsView", "ShownEquation", "show"]

_MODELS = {"gtap7": gtap7}


def show(what: str, *, closure: Any = None) -> EquationsView:
    """The equations of a block (``"gtap7:production"``), with the names of the code.

    ``closure`` picks the form another closure of the model gives; by default it is the
    model's default closure."""
    model, _, block = what.partition(":")
    module = _MODELS.get(model)
    if module is None or block not in module.BLOCKS:
        valid = ", ".join(f"{m}:{b}" for m, mod in _MODELS.items() for b in mod.BLOCKS)
        raise EquationError(f"there is no block {what!r}; the blocks are: {valid}")
    forms = {c: module.describe(block, c, closure) for c in module.cases(closure)}
    equations = []
    for name, formula in forms["ordinary"].items():
        others = {
            module.CASES[case]: to_latex(form[name])
            for case, form in forms.items()
            if form[name] != formula
        }
        notes = module.notes(name, [form[name] for form in forms.values()], closure)
        equations.append(ShownEquation(name, to_latex(formula), others, notes))
    return EquationsView(what, equations)
