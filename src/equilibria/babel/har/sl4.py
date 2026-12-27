"""Levels of a GEMPACK solution read straight from the ``.sl4``, without sltoht.

The ``.sl4`` is a HAR file. Besides the % changes, it holds the pre (LEVB) and
post (LEVA) levels of every variable that has them, in one array with pointers. This
module locates them per variable; :mod:`equilibria.babel.har.sl4_levels` is the
convention of the levels ``.har`` that ``export_sl4_levels.py`` writes.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

HAS_LEVEL = "y"  # LVOK of a variable with a level


@dataclass(frozen=True)
class Sl4Levels:
    """Levels of one ``.sl4`` variable: pre (LEVB) and post (LEVA), with the shape
    of its sets. A scalar has ``set_elements == []`` and shape ``()``."""

    set_elements: list[list[str]]
    pre: np.ndarray
    post: np.ndarray


# Headers of the .sl4 needed to locate the levels of each variable. All the
# per-variable ones follow the SOLUTION list (condensed + backsolved); those of the
# whole model (VCSP/VCSN, VCNI) also hold the omitted ones and do not align with VARS.
_LAYOUT_HEADERS = (
    "VARS",  # variable names
    "VCNA",  # how many arguments each one has
    "VCAR",  # set number (1-based in STNM) of each argument, in sequence
    "SSZ",  # size of each set
    "ELAD",  # where its elements start in STEL (1-based)
    "STEL",  # elements of all the sets
)
_SL4_HEADERS = (
    *_LAYOUT_HEADERS,
    "LVOK",  # "y" if the variable has a level
    "PLEV",  # where its levels start in LEVB/LEVA (1-based)
    "LEVB",  # pre-simulation levels
    "LEVA",  # post-simulation levels
)


def _layout(
    path: str | Path, extra: tuple[str, ...] = ()
) -> tuple[dict, list[str], list[list[list[str]]]]:
    """Headers of the ``.sl4`` and, per variable of ``VARS``, its name and the element
    labels of each of its sets (empty for a scalar)."""
    from equilibria.babel.har.reader import read_har

    headers = read_har(str(path))
    missing = [h for h in (*_LAYOUT_HEADERS, *extra) if h not in headers]
    if missing:
        raise ValueError(f"{path}: the .sl4 does not have the headers {missing}")
    col = _col(headers)
    names = [str(v).strip() for v in col("VARS")]
    n_args, set_of_arg = col("VCNA"), col("VCAR")
    first_arg = np.concatenate(([0], np.cumsum(n_args)[:-1]))
    size, first_elem, elements = col("SSZ"), col("ELAD"), col("STEL")
    sets_of: list[list[list[str]]] = []
    for i in range(len(names)):
        a0 = int(first_arg[i])
        sets = [int(s) - 1 for s in set_of_arg[a0 : a0 + int(n_args[i])]]
        sets_of.append(
            [
                [
                    str(e).strip()
                    for e in elements[first_elem[s] - 1 : first_elem[s] - 1 + size[s]]
                ]
                for s in sets
            ]
        )
    return headers, names, sets_of


def _col(headers: dict) -> Callable[[str], np.ndarray]:
    return lambda name: np.asarray(headers[name].array).reshape(-1)


def read_sl4_levels(path: str | Path) -> dict[str, Sl4Levels | None]:
    """Levels of every variable of a GEMPACK solution, read from the ``.sl4``.

    ``None`` = the variable has no level in the ``.sl4`` (``LVOK`` != "y"). Cells
    are in FORTRAN order (first index fastest), as in ``sl4dump``. Levels are
    REAL*4 in the file. ``ValueError`` if a header is missing or a pointer
    goes outside ``LEVB``/``LEVA``.
    """
    headers, names, sets_of = _layout(path, ("LVOK", "PLEV", "LEVB", "LEVA"))
    col = _col(headers)
    has_level, first_level = col("LVOK"), col("PLEV")
    pre_all = col("LEVB").astype(np.float64)
    post_all = col("LEVA").astype(np.float64)

    out: dict[str, Sl4Levels | None] = {}
    for i, name in enumerate(names):
        if str(has_level[i]).strip() != HAS_LEVEL:
            out[name] = None
            continue
        set_elements = sets_of[i]
        shape = tuple(len(e) for e in set_elements)
        n = int(np.prod(shape))
        p0 = int(first_level[i]) - 1
        if p0 < 0 or p0 + n > pre_all.size:
            raise ValueError(
                f"{path}: the levels of {name!r} ({n} cells from {p0 + 1}) go "
                f"outside LEVB/LEVA ({pre_all.size})"
            )
        out[name] = Sl4Levels(
            set_elements,
            pre_all[p0 : p0 + n].reshape(shape, order="F"),
            post_all[p0 : p0 + n].reshape(shape, order="F"),
        )
    return out


@dataclass(frozen=True)
class Sl4Change:
    """Cumulative change of one variable of the ``.sl4`` (CUMS): a % change for
    ``kind == "p"`` and a plain change for ``"c"``. ``values`` has the shape of its sets
    (a scalar has ``set_elements == []`` and shape ``()``)."""

    set_elements: list[list[str]]
    kind: str
    values: np.ndarray


@dataclass(frozen=True)
class Sl4Changes:
    """Solution of an ``.sl4``: ``changes`` of every variable that could be placed, and
    ``unplaced[var]`` = why one could not (partly exogenous: the ``.sl4`` stores which
    components are endogenous only as a compressed list we do not decode)."""

    changes: dict[str, Sl4Change]
    unplaced: dict[str, str]


def read_sl4_changes(path: str | Path) -> Sl4Changes:
    """Cumulative changes of every variable of a GEMPACK solution, read from the ``.sl4``.

    ``CUMS`` holds only the cumulatively-retained endogenous components, ``CMND`` per
    variable, from ``PCUM`` (1-based), in FORTRAN order. A fully exogenous variable
    (``CMND == 0``) changes by 0 except at its shocked components, read from the file's
    own arrays: ``SHCK`` counts them, ``PSHK`` (1-based) is where its values start in
    ``SHOC`` and ``SHCL`` lists their 1-based positions within the variable, in
    variable order (omitted when every component is shocked). A shock count that does
    not match the positions found is an error, never a silent zero. A variable
    with some but not all components endogenous cannot be placed and is reported in
    ``unplaced``.
    """
    headers, names, sets_of = _layout(
        path, ("CMND", "PCUM", "CUMS", "VCTP", "VNCP", "SHCK", "PSHK", "SHOC", "SHCL")
    )
    col = _col(headers)
    n_comp, n_cum, start = col("VNCP"), col("CMND"), col("PCUM")
    kind, n_shock = col("VCTP"), col("SHCK")
    cums = col("CUMS").astype(np.float64)
    start_shock, shock_values, shock_list = col("PSHK"), col("SHOC"), col("SHCL")
    next_listed = 0  # SHCL is consumed in variable order
    out: dict[str, Sl4Change] = {}
    unplaced: dict[str, str] = {}
    for i, name in enumerate(names):
        shape = tuple(len(e) for e in sets_of[i])
        n = int(np.prod(shape))
        if n != int(n_comp[i]):
            raise ValueError(
                f"{path}: {name!r} has {n} cells but VNCP says {n_comp[i]}"
            )
        k = str(kind[i]).strip()
        if n_cum[i] == n and n > 0:
            p0 = int(start[i]) - 1
            if p0 < 0 or p0 + n > cums.size:
                raise ValueError(f"{path}: the results of {name!r} leave CUMS")
            values = cums[p0 : p0 + n].reshape(shape, order="F")
        elif n_cum[i] == 0 or n == 0:
            flat = np.zeros(n)
            k_shock = int(n_shock[i])
            if k_shock:
                if k_shock > n:
                    raise ValueError(
                        f"{path}: {name!r} has {k_shock} shocks for {n} cells"
                    )
                if k_shock == n:
                    pos = np.arange(n)
                else:
                    pos = shock_list[next_listed : next_listed + k_shock] - 1
                    next_listed += k_shock
                v0 = int(start_shock[i]) - 1
                vals = shock_values[v0 : v0 + k_shock]
                if (
                    len(pos) != k_shock
                    or len(vals) != k_shock
                    or int(np.max(pos)) >= n
                    or int(np.min(pos)) < 0
                ):
                    raise ValueError(
                        f"{path}: the shocks of {name!r} (SHCK={k_shock}) are not placeable"
                    )
                flat[pos] = vals
            values = flat.reshape(shape, order="F")
        else:
            if int(n_shock[i]) and int(n_shock[i]) < n:
                next_listed += int(n_shock[i])  # keep SHCL aligned for later variables
            unplaced[name] = (
                f"{int(n_cum[i])} of {n} components endogenous"
                f"{' and some shocked' if n_shock[i] else ''}: the list of which ones "
                "is not decoded"
            )
            continue
        out[name] = Sl4Change(sets_of[i], k, values)
    return Sl4Changes(out, unplaced)
