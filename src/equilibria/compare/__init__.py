"""equilibria.compare: compares two solutions of the same model, cell by cell, in levels.

A source (a GAMS ``.gdx``, a GEMPACK ``.sl4``, a solved Pyomo model or a dict) gives a
:class:`Solution`; the user says in a :class:`Mapping` what corresponds to what;
:func:`compare` pairs the cells, measures them and returns a :class:`Report`::

    from equilibria.compare import Mapping, compare, from_gdx, from_pyomo

    report = compare(
        from_gdx("gams.gdx", period_dim=-1),
        from_pyomo(model, period_dim=-1),
        Mapping.from_yaml("map.yaml"),
        reference="a",
    )
    print(report.summary)

From the terminal (see :mod:`equilibria.compare.cli`)::

    equilibria compare gams.gdx equilibria.json --map map.yaml --period-dim -1 \
        --out report.json --fail-below 99
"""

from equilibria.compare.errors import CompareError, MappingError
from equilibria.compare.mapping import CellExclusion, Mapping, Scale, Tolerance
from equilibria.compare.report import (
    Cell,
    ExcludedCell,
    Exclusion,
    Report,
    Unmatched,
    compare,
)
from equilibria.compare.solution import Solution
from equilibria.compare.sources import from_dict, from_gdx, from_har, from_pyomo

__all__ = [
    "Cell",
    "CellExclusion",
    "CompareError",
    "ExcludedCell",
    "Exclusion",
    "Mapping",
    "MappingError",
    "Report",
    "Scale",
    "Solution",
    "Tolerance",
    "Unmatched",
    "compare",
    "from_dict",
    "from_gdx",
    "from_har",
    "from_pyomo",
]
