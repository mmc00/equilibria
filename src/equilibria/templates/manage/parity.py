"""MANAGE's solution as the compare module reads it (ADR-0009).

``compare/maps/manage.yaml`` pairs each variable family of ``MANAGE``
(A) with GAMS's (B), with GAMS's own domain on both sides: A's cells carry the
vintage index ``v = ""`` that Python drops (``calibration.gams_cell``), so no
dimension is dropped in the map.

GHA_BaU.gdx holds the levels rescale.inc scaled. Where a family's rule is a
power of ``reScale``/``reEscale``/``usd`` over every record, B divides by those
scalars (``from_gdx(params=SCALES)``). Eight rules cannot be written that way
(``rescale.py``): ``atFmSup`` (only its ``inst`` records), ``xfac`` (only
``flagXFac``), ``tEmi`` (``reScale/reEscale``, a negative power), the
emissions written on part of their domain (``emiComm`` on ``emiCommFlag``,
``emiFact`` on ``actFp`` x ``aact``, ``emiXP`` on ``aact``), ``emiInt``
(``reEscale/reScale``) and ``lCovArea`` (``1/(inScale·usd)``). For those
A carries ``<var>_to_gdx`` = 1 / the factor where the rule applies and 1
elsewhere, so A / it is A in the GDX's units.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from pathlib import Path
from typing import Any

from equilibria.babel.gdx.reader import read_variable_values
from equilibria.compare.mapping import Mapping
from equilibria.compare.solution import Solution
from equilibria.compare.sources import from_dict, from_gdx
from equilibria.templates.manage.calibration import VARIABLES, gams_cell
from equilibria.templates.manage.data import open_gdx
from equilibria.templates.manage.rescale import RESCALED
from equilibria.templates.manage.vintages import NEW, VINTAGE_AT, split_key

SCALES: tuple[str, ...] = ("reScale", "reEscale", "usd")
# variables GAMS declares with no year: dummy, the CNS objective
# (model.inc:686, e_dummy :3609). Its one GDX record is the level of the solve
# it belongs to, the solve year's; it has no level of another year.
YEARLESS: tuple[str, ...] = ("dummy",)
# the rescale.inc rules that are not a power of the scalars over every record
ON_A: tuple[str, ...] = (
    "atFmSup", "xfac", "tEmi", "emiComm", "emiFact", "emiXP", "emiInt", "lCovArea",
    "rtEmi", "tEmiD0", "xfacNew",
)  # fmt: skip
#: The maps beside ``manage.yaml``, by a variable only their models have.
EXTRA_MAPS = {"tEmiD0": "manage_emission_tax", "xfacNew": "manage_vintages"}


def families(model: Any) -> tuple[str, ...]:
    """The variable families both sides name: the model's, less the lags."""
    return tuple(n for n in model.var_names() if n in VARIABLES)


def compare_map(model: Any) -> Mapping:
    """The compare map of ``model``: ``manage.yaml``, and the variables of the
    emission tax (``manage_emission_tax.yaml``) and of old and new capital
    (``manage_vintages.yaml``) when the model has them."""
    out = Mapping.builtin("manage")
    for var, name in EXTRA_MAPS.items():
        if var in model.var_names():
            more = Mapping.builtin(name)
            out = replace(
                out,
                variables=(*out.variables, *more.variables),
                cell_exclusions=(*out.cell_exclusions, *more.cell_exclusions),
            )
    return out


def model_solution(
    model: Any,
    bau_path: Path,
    years: Iterable[str] = ("2014", "2015"),
    cells: set[tuple[str, tuple]] | None = None,
    scaled: bool = True,
) -> Solution:
    """A: every cell of ``model`` in ``years`` (or only ``cells``, ``(name,
    key)`` without the period), keyed as GAMS keys it, the period last; with
    the ``<var>_to_gdx`` tables when ``scaled``."""
    data: dict[str, dict[tuple, float]] = {}
    for name in families(model):
        out: dict[tuple, float] = {}
        for year in years:
            values = model.values(name, year)
            for key, v in values.items():
                if cells is not None and (name, key) not in cells:
                    continue
                out[(*gams_cell(name, key), year)] = v
        if out:
            data[name] = out
    params: dict[str, dict[tuple, float]] = {}
    if scaled:
        gdx = open_gdx(Path(bau_path))
        for name in (n for n in ON_A if n in model.var_names()):
            # the rule and the set it reads have GAMS's vintage: Old, New
            vintages = "xfacNew" in model.var_names() and name.startswith("xfac")
            vintage = ("New" if name.endswith(NEW) else "Old") if vintages else ""
            rule = RESCALED[(name.removesuffix(NEW) if vintages else name).lower()]
            factor = rule.factor(gdx.scale)
            table: dict[tuple, float] = {}
            for key in model.var_cells(name, next(iter(years))):
                gkey = gams_cell(name, key)
                raw = (*gkey[:-1], vintage) if vintages else gkey
                table[gkey] = 1 / factor if rule.applies(raw, gdx.member) else 1.0
            params[f"{name}_to_gdx"] = table
    return from_dict(data, period_dim=-1, origin="MANAGE", params=params)


def gdx_solution(bau_path: Path, names: Iterable[str]) -> Solution:
    """B: GHA_BaU.gdx's levels of ``names``, every year, with the scalars; a
    ``YEARLESS`` variable's record at the last year solved."""
    names = list(names)
    split = {n for n in names if n.endswith(NEW) and n[:-3].lower() in VINTAGE_AT}
    yearly = [n for n in names if n not in YEARLESS and n not in split]
    out = from_gdx(bau_path, period_dim=-1, variables=yearly, params=list(SCALES))
    gdx = open_gdx(Path(bau_path))
    levels, ndim = dict(out.levels), dict(out.ndim)
    if split:
        for name in [n for n in levels if n.lower() in VINTAGE_AT]:
            cells = levels.pop(name)
            levels[name] = {}
            for (year, key), v in cells.items():
                symbol, at = split_key(name, key)
                levels.setdefault(symbol, {})[year, at] = v
                ndim[symbol] = ndim[name]
    for name in (n for n in names if n in YEARLESS):
        records = read_variable_values(gdx.data, name)
        levels[name] = {(gdx.years[-1], k): r["level"] for k, r in records.items()}
        ndim[name] = 0
    return replace(out, levels=levels, ndim=ndim)
