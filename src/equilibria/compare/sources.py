"""Sources: they read a solution and return it as a :class:`Solution`.

Every source asks to be TOLD where the period comes from: ``period_dim`` (the position of the
period dimension in the index, e.g. ``-1`` for ``xp(r,a,t)``) or ``period`` (a fixed name for a
solution without periods). It is never guessed. Only levels are read.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

from equilibria.compare.errors import CompareError
from equilibria.compare.solution import CellKey, Index, Solution


def _period_rule(period_dim: int | None, period: str | None) -> None:
    if (period_dim is None) == (period is None):
        raise CompareError("give exactly one of 'period_dim' and 'period'")


def _split(key: Index, period_dim: int | None, period: str | None) -> CellKey:
    if period is not None:
        return period, key
    if period_dim is None:
        raise CompareError("give exactly one of 'period_dim' and 'period'")
    n = len(key)
    if not -n <= period_dim < n:
        raise CompareError(f"period_dim={period_dim} is outside the index {key}")
    i = period_dim % n
    return key[i], key[:i] + key[i + 1 :]


def _no_period_dim(dimension: int, period_dim: int | None) -> str:
    """Why a variable of ``dimension`` does not have the period dimension that was given
    (empty if it has it).
    """
    if period_dim is None or -dimension <= period_dim < dimension:
        return ""
    return f"has {dimension} dimensions: there is no period dimension {period_dim}"


def _as_index(key: Any) -> Index:
    if isinstance(key, tuple):
        return tuple(map(str, key))
    if key is None:
        return ()
    return (str(key),)


def _add(
    levels: dict[str, dict[CellKey, float]],
    ndim: dict[str, int],
    var: str,
    cells: Iterable[tuple[Any, Any]],
    period_dim: int | None,
    period: str | None,
    full_ndim: int | None = None,
) -> None:
    out: dict[CellKey, float] = {}
    for raw_key, raw_val in cells:
        if raw_val is None:
            continue  # no level: the cell is absent (unpaired), it never "passes"
        key = _split(_as_index(raw_key), period_dim, period)
        n = len(key[1])
        if ndim.setdefault(var, n) != n:
            raise CompareError(
                f"{var}: indices of different lengths ({ndim[var]} and {n})"
            )
        if key in out:
            raise CompareError(f"{var}: repeated cell {key}")
        out[key] = float(raw_val)
    if var not in ndim and full_ndim is not None:
        ndim[var] = full_ndim - (1 if period is None else 0)
    levels[var] = out


def _read_variables(
    found: Iterable[tuple[str, int, Callable[[], Iterable[tuple[Any, Any]]]]],
    period_dim: int | None,
    period: str | None,
    explicit: bool,
    origin: str,
) -> tuple[dict[str, dict[CellKey, float]], dict[str, int], dict[str, str]]:
    """Reads ``(name, dimension, cells)`` of a source with declared variables.

    A variable without the period dimension is an error if it was asked for by name
    (``explicit``); when everything is read, it goes to ``skipped`` with the reason. ``cells``
    is lazy: it is read only if the variable is accepted.
    """
    levels: dict[str, dict[CellKey, float]] = {}
    ndim: dict[str, int] = {}
    skipped: dict[str, str] = {}
    for name, dimension, cells in found:
        why = _no_period_dim(dimension, period_dim)
        if why:
            if explicit:
                raise CompareError(f"{origin}: {name!r} {why}")
            skipped[name] = why
            continue
        _add(levels, ndim, name, cells(), period_dim, period, full_ndim=dimension)
    return levels, ndim, skipped


def _params(
    params: Mapping[str, Mapping[Any, Any]] | None, origin: str
) -> dict[str, dict[Index, float]]:
    """``{name: {indices: value}}`` of a source, checked (without period)."""
    out: dict[str, dict[Index, float]] = {}
    for name, cells in (params or {}).items():
        table: dict[Index, float] = {}
        width: int | None = None
        for raw_key, raw_val in cells.items():
            key = _as_index(raw_key)
            if width is None:
                width = len(key)
            elif len(key) != width:
                raise CompareError(
                    f"{origin}: parameter {name!r} has indices of different lengths"
                )
            table[key] = float(raw_val)
        out[str(name)] = table
    return out


def from_dict(
    data: Mapping[str, Mapping[Any, Any]],
    *,
    period_dim: int | None = None,
    period: str | None = None,
    origin: str = "dict",
    params: Mapping[str, Mapping[Any, Any]] | None = None,
) -> Solution:
    """``{var: {indices: level}}``. An index that is not a tuple counts as a tuple of one.

    ``params`` (``{name: {indices: value}}``) are parameters of this same source for the
    ``divide_by`` of the map.
    """
    _period_rule(period_dim, period)
    levels: dict[str, dict[CellKey, float]] = {}
    ndim: dict[str, int] = {}
    for var, cells in data.items():
        _add(levels, ndim, str(var), cells.items(), period_dim, period)
    return Solution(levels, ndim, origin, params=_params(params, origin))


def from_gdx(
    path: str | Path,
    *,
    period_dim: int | None = None,
    period: str | None = None,
    variables: Iterable[str] | None = None,
    params: Iterable[str] | None = None,
) -> Solution:
    """Levels (``.L``) of the variables of a GAMS ``.gdx``.

    ``params`` names the parameters of the GDX that are read for the ``divide_by`` of the map
    (``Mapping.params(side)``).

    It reads with :mod:`equilibria.babel.gdx` (no GAMS). ``variables`` limits what is read; by
    default, all of them.

    GAMS does not write the records with every attribute at its default, that is, with level 0.
    So the :class:`Solution` has ``absent_is_zero=True``: in the comparison, a cell that the
    other side has and the GDX does not is 0, if the variable has some record in that period (the
    domain comes from the cells of the other side, not from the sets of the GDX). With no record
    in the period, the cell stays unpaired.
    """
    from equilibria.babel.gdx.reader import (
        get_parameters,
        get_variables,
        read_gdx,
        read_parameter_values,
        read_variable_values,
    )

    _period_rule(period_dim, period)
    data = read_gdx(path)
    gdx_vars = {v["name"]: v for v in get_variables(data)}
    names = list(gdx_vars) if variables is None else list(variables)
    for name in names:
        if name not in gdx_vars:
            raise CompareError(f"{path}: there is no variable {name!r}")

    def cells(name: str) -> Callable[[], Iterable[tuple[Any, Any]]]:
        return lambda: (
            (k, rec["level"]) for k, rec in read_variable_values(data, name).items()
        )

    levels, ndim, skipped = _read_variables(
        ((n, int(gdx_vars[n]["dimension"]), cells(n)) for n in names),
        period_dim,
        period,
        variables is not None,
        str(path),
    )
    gdx_params = {p["name"] for p in get_parameters(data)}
    for name in params or ():
        if name not in gdx_params:
            raise CompareError(f"{path}: there is no parameter {name!r}")
    table = _params(
        {n: read_parameter_values(data, n) for n in params or ()}, str(path)
    )
    return Solution(levels, ndim, str(path), skipped, absent_is_zero=True, params=table)


def from_pyomo(
    model: Any,
    *,
    period_dim: int | None = None,
    period: str | None = None,
    variables: Iterable[str] | None = None,
    params: Mapping[str, Mapping[Any, Any]] | Iterable[str] | None = None,
) -> Solution:
    """Values of the variables (``pyo.Var``) of a solved Pyomo model.

    A variable without a value (``None``) gives no cell. ``variables`` limits what is read; by
    default, every active ``Var`` of the model.

    ``params``, for the ``divide_by`` of the map: names of ``Param`` of the model, or the tables
    that the code of the model computes when they are not ``Param`` (e.g. ``xscale_data`` of
    GTAP), as ``{name: {indices: value}}``.
    """
    from pyomo.environ import Param, Var
    from pyomo.environ import value as pyo_value

    _period_rule(period_dim, period)
    if variables is None:
        comps = list(model.component_objects(Var, active=True, descend_into=True))
    else:
        comps = []
        for name in variables:
            c = model.find_component(name)
            if c is None or c.ctype is not Var:
                raise CompareError(f"the model has no variable {name!r}")
            comps.append(c)
    levels, ndim, skipped = _read_variables(
        ((c.name, c.dim(), lambda c=c: ((k, c[k].value) for k in c)) for c in comps),
        period_dim,
        period,
        variables is not None,
        "pyomo",
    )
    if params is None or isinstance(params, Mapping):
        table = _params(cast("Mapping[str, Mapping[Any, Any]] | None", params), "pyomo")
    else:
        found: dict[str, Mapping[Any, Any]] = {}
        for name in params:
            c = model.find_component(name)
            if c is None or c.ctype is not Param:
                raise CompareError(f"the model has no parameter {name!r}")
            found[name] = {k: pyo_value(c[k]) for k in c}
        table = _params(found, "pyomo")
    return Solution(levels, ndim, "pyomo", skipped, params=table)


_CONVERSION_HINT = (
    "Give the .sl4 of the solution itself, or convert it to a .har of LEVELS "
    "(LEVB/LEVA) con data/gtap7/gempack/tools/export_sl4_levels.py (it uses `sltoht -SHL -SIC`)."
)


def from_har(
    path: str | Path,
    *,
    variables: Iterable[str] | None = None,
) -> Solution:
    """Levels of a GEMPACK solution from its ``.sl4`` or its ``.har`` of LEVELS.

    The ``.sl4`` is read as it is (:func:`equilibria.babel.har.sl4_levels.read_sl4_levels`). The
    ``.har`` is the output of ``data/gtap7/gempack/tools/export_sl4_levels.py``; the convention is
    in :mod:`equilibria.babel.har.sl4_levels`. Periods: ``pre`` (LEVB) and ``post`` (LEVA); a
    ``.har`` with LEVA alone has only ``post``.

    A variable without a level (listed in ``NOLV``, or with the marker 1e10 in ALL its cells in an
    old ``.har``) gives no cells: it goes to ``Solution.no_level`` and, if the map asks for it,
    the report declares it excluded. The marker in only some cells is an error. So is a ``.har``
    of % changes: the message says how to convert it. ``variables`` limits what is read; by
    default, all of them.
    """
    import numpy as np

    from equilibria.babel.har import sl4_levels as lv
    from equilibria.babel.har.reader import read_har

    path = Path(path)
    if path.suffix.lower() == ".sl4":
        return _from_sl4(path, variables)
    headers = read_har(str(path))
    pct = [h for h in lv.PERCENT_CHANGE_HEADERS if h in headers]
    if pct:  # one is enough: a .har of % changes is never read as levels
        raise CompareError(
            f"{path}: it is a sltoht .har of % CHANGES (it has {'/'.join(pct)}), "
            f"not of levels. {_CONVERSION_HINT}"
        )
    # With NOLV the file follows the rule of #127: each LEVA has its LEVB.
    with_levb = lv.NO_LEVEL_HEADER in headers

    no_level: dict[str, str] = {}
    if lv.NO_LEVEL_HEADER in headers:
        for name in headers[lv.NO_LEVEL_HEADER].array.ravel():
            no_level[str(name).strip()] = (
                f"no level in GEMPACK (header {lv.NO_LEVEL_HEADER} of {path.name})"
            )

    def cells(var: str, ha: Any, period: str) -> dict[CellKey, float]:
        arr = np.asarray(ha.array, dtype=np.float64)
        sentinel = arr == lv.NO_LEVEL
        if sentinel.any() and not sentinel.all():
            raise CompareError(
                f"{path}: {var!r} has the marker 1e10 in {int(sentinel.sum())} of "
                f"{sentinel.size} cells; in GEMPACK a variable has levels or not, never a single cell"
            )
        if not ha.set_elements:  # a scalar: the HAR stores it as (1,) with no sets
            return {(period, ()): float(arr.ravel()[0])}
        return _cells_by_label(arr, ha.set_elements, period)

    leva: dict[str, tuple[str, Any]] = {}
    for hid, ha in headers.items():
        if not lv.is_leva_header(hid):
            continue
        if np.asarray(ha.array).dtype.kind not in "fiu":
            raise CompareError(f"{path}: the LEVA header {hid} is not numeric")
        leva[lv.variable_name(ha.long_name)] = (hid, ha)
    wanted = list(leva) if variables is None else list(variables)
    for name in wanted:
        if name not in leva and name not in no_level:
            raise CompareError(f"{path}: there is no variable {name!r}")

    levels: dict[str, dict[CellKey, float]] = {}
    ndim: dict[str, int] = {}
    for name in wanted:
        if name in no_level:
            continue
        hid, ha = leva[name]
        post = cells(name, ha, "post")
        if all(v == lv.NO_LEVEL for v in post.values()):
            no_level[name] = f"no level in GEMPACK (marker 1e10 in {path.name})"
            continue
        bid = lv.levb_header(hid)
        levb = headers.get(bid)
        if levb is None:
            if with_levb:
                raise CompareError(
                    f"{path}: {name!r} has no LEVB {bid} (the file has "
                    f"{lv.NO_LEVEL_HEADER}, so it must have it)"
                )
            pre = {}  # an old .har, LEVA alone: only post
        else:
            if levb.long_name != lv.levb_long_name(ha.long_name):
                raise CompareError(
                    f"{path}: the long_name of {bid} ({levb.long_name!r}) is not the "
                    f"LEVB of {hid} ({lv.levb_long_name(ha.long_name)!r})"
                )
            pre = cells(name, levb, "pre")
            if all(v == lv.NO_LEVEL for v in pre.values()):
                raise CompareError(
                    f"{path}: {name!r} has the marker 1e10 in all its LEVB {bid} "
                    "but not in its LEVA: it is not taken as a level"
                )
        levels[name] = {**pre, **post}
        ndim[name] = len(ha.set_elements)
    return Solution(levels, ndim, str(path), no_level=no_level)


def _from_sl4(path: Path, variables: Iterable[str] | None) -> Solution:
    """:func:`from_har` for a ``.sl4``: the levels are read from the file itself."""
    from equilibria.babel.har.sl4 import read_sl4_levels

    try:
        found = read_sl4_levels(path)
    except (ValueError, OSError) as e:  # a .sl4 that is unreadable, cut or incomplete
        raise CompareError(f"{path}: its levels could not be read ({e})") from e
    wanted = list(found) if variables is None else list(variables)
    unknown = [name for name in wanted if name not in found]
    if unknown:
        raise CompareError(f"{path}: there is no variable {unknown[0]!r}")

    # As NOLV in the .har: every variable without a level is declared, asked for or not.
    no_level = {
        name: f"no level in GEMPACK (LVOK of {path.name})"
        for name, var in found.items()
        if var is None
    }
    levels: dict[str, dict[CellKey, float]] = {}
    ndim: dict[str, int] = {}
    for name in wanted:
        var = found[name]
        if var is None:
            continue
        levels[name] = {
            **_cells_by_label(var.pre, var.set_elements, "pre"),
            **_cells_by_label(var.post, var.set_elements, "post"),
        }
        ndim[name] = len(var.set_elements)
    return Solution(levels, ndim, str(path), no_level=no_level)


def _cells_by_label(
    arr: Any, set_elements: Sequence[Sequence[Any]], period: str
) -> dict[CellKey, float]:
    """The cells of ``arr`` with their index in labels of ``set_elements``."""
    import numpy as np

    return {
        (period, tuple(str(set_elements[d][i]) for d, i in enumerate(pos))): float(
            arr[pos]
        )
        for pos in np.ndindex(arr.shape)
    }
