"""Read the fields of Pyomo's ``results.solver`` without its traps.

``results.solver`` is a ListContainer:

- ``.get()`` does not delegate to the first element and always returns the default;
- attribute access does delegate, but an undeclared field (``iterations``, ``time``)
  raises ``AttributeError`` and a declared one with no value (``message``) comes back
  as ``UndefinedData``, which is truthy and ``str()`` turns into "<undefined>";
- the ``.sol`` reader escapes ":" as "\\x3a" in the message.

No AMPL solver fills ``iterations`` (measured with Ipopt 3.14.19 and PATH 4.7.03 /
5.0.05); PATH gives the count in its message ("50 iterations (0 for crash); ...").
"""

from __future__ import annotations

import re
from typing import Any


def solver_field(results: Any, name: str) -> Any:
    """One field of ``results.solver``, or None if the solver did not give it."""
    from pyomo.opt.results.container import UndefinedData

    val = getattr(results.solver, name, None)
    return None if isinstance(val, UndefinedData) else val


def solver_message(results: Any) -> str | None:
    """Solver message without the ``.sol`` reader's "\\x3a" escape; None if absent."""
    msg = solver_field(results, "message")
    return None if msg is None else str(msg).replace("\\x3a", ":")


def iterations_from_message(message: str) -> int | None:
    """The count in an AMPL message like "68 iterations (0 for crash); ..." (PATH)."""
    match = re.search(r"(\d+) iterations", message)
    return int(match.group(1)) if match else None


def solver_iterations(results: Any) -> int | None:
    """Iterations the solver reports: the field if present, else from its message.

    None if it does not report them (Ipopt via AMPL, e.g.): unknown, not 0.
    """
    iterations = solver_field(results, "iterations")
    if iterations is not None:
        return iterations
    msg = solver_message(results)
    return iterations_from_message(msg) if msg else None
