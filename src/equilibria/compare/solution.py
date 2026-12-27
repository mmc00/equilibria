"""Solution: the common format of the sources.

Levels by ``(variable, period, indices)`` with the names OF THE SOURCE: it translates
nothing (the map does). The sources of :mod:`equilibria.compare.sources` are the usual
way to build one.
"""

from __future__ import annotations

from dataclasses import dataclass, field

Index = tuple[str, ...]
CellKey = tuple[str, Index]  # (period, indices without the period)


@dataclass(frozen=True)
class Solution:
    """The levels of a solution.

    ``levels[var][(period, indices)] = level``; ``ndim[var]`` is the number of dimensions of
    ``var`` WITHOUT the period (known even when the variable has no cells). ``origin``
    describes the source, only for the messages. ``skipped[var]`` says why a variable of the
    source could not be read (e.g. a scalar without the period dimension that was given); a
    map that asks for it is an error.

    ``absent_is_zero`` (set by :func:`~equilibria.compare.sources.from_gdx`): the source
    leaves out the cells with level 0, as GAMS does when it writes a ``.gdx``. When the cells
    are paired, one that the other side has and this source does not is 0 if the variable has
    some record in that period; if it has none, the cell stays unpaired.

    ``params[name][indices] = value``: parameters of the SAME source (e.g. the ``xscale``
    scales of GAMS and equilibria), without period, for the ``divide_by`` of the map.
    ``no_level[var]`` says why a variable of the source has no level (GEMPACK, header
    ``NOLV``): if the map asks for it, it is excluded and the report says so.
    """

    levels: dict[str, dict[CellKey, float]]
    ndim: dict[str, int]
    origin: str = field(default="")
    skipped: dict[str, str] = field(default_factory=dict)
    absent_is_zero: bool = False
    params: dict[str, dict[Index, float]] = field(default_factory=dict)
    no_level: dict[str, str] = field(default_factory=dict)

    def periods(self) -> list[str]:
        """The periods present, in the order they appear (not sorted)."""
        seen: dict[str, None] = {}
        for cells in self.levels.values():
            for period, _ in cells:
                seen.setdefault(period, None)
        return list(seen)
