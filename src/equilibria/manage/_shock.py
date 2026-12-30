"""shock() of the manage door: a ``Shock`` checked before any build or solve."""

from __future__ import annotations

from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import MANAGEData
from equilibria.templates.manage.shocks import Key, Shock, _not_cells, unknown_cells


def shock(
    s: Shock, data: MANAGEData, closure: MANAGEClosureConfig
) -> dict[str, dict[Key, tuple[float, float]]]:
    """The exercise's shock (``s.levels(data)``), after checking that every
    variable is one of the run's, every change reaches at least one cell, every
    cell is fixed in the solve year (by the baseline or by ``closure.hold``) and
    ``s.steps >= 1``. A cell the baseline leaves free needs
    ``ClosureConfig.baseline().holding(shock, data)``."""
    if s.steps < 1:
        raise ValueError(f"shock {s.name!r}: steps must be at least 1, got {s.steps}")
    names = {*data.base, *data.fixed}
    known = {n.lower(): n for n in names}
    unknown = sorted({c.var for c in s.changes if c.var not in names})
    if unknown:
        spelt = [
            f"{u} (did you mean {known[u.lower()]}?)"
            for u in unknown
            if u.lower() in known
        ]
        missing = [u for u in unknown if u.lower() not in known]
        raise ValueError(
            f"shock {s.name!r}: not variables of this run: "
            f"{', '.join(spelt + missing)}; names are case-sensitive"
        )
    for c in s.changes:
        try:
            cells = c.cells(data)
        except KeyError as e:  # a set name the run does not have
            raise ValueError(f"shock {s.name!r}: the change on {c.var}: {e}") from e
        if not cells:
            raise ValueError(
                f"shock {s.name!r}: the change on {c.var} reaches no cell "
                "(a set with no members in this run?)"
            )
    if bad := unknown_cells(s, data):
        raise ValueError(_not_cells(s.name, bad))
    fixed = {
        k.lower(): {_strip(key) for key in v} for k, v in data.closure_cells.items()
    }
    held = set(closure.hold)
    free = [
        (var, key)
        for var, key in s.cells(data)
        if key not in fixed.get(var.lower(), set()) and (var, key) not in held
    ]
    if free:
        shown = ", ".join(f"{v}{k}" for v, k in free[:5])
        raise ValueError(
            f"shock {s.name!r}: {len(free)} cell(s) the baseline leaves free "
            f"({shown}); hold them with "
            "ClosureConfig.baseline().holding(shock, data)"
        )
    return s.levels(data)


def _strip(key: Key) -> Key:
    """A GDX key without the vintage ``""`` Python drops (``shocks._strip``)."""
    return tuple(k for k in key if k != "")
