"""MANAGE's solution as the compare module reads it (ADR-0009).

``compare/maps/manage.yaml`` pairs each variable family of ``ManageTemplate``
(A) with GAMS's (B), with GAMS's own domain on both sides: A's cells carry the
vintage index ``v = ""`` that Python drops (``calibration.gams_cell``), so no
dimension is dropped in the map.

GHA_BaU.gdx holds the levels rescale.inc scaled. Where a family's rule is a
power of ``reScale``/``reEscale``/``usd`` over every record, B divides by those
scalars (``from_gdx(params=SCALES)``). Three rules cannot be written that way
(``rescale.py``): ``atFmSup`` (only its ``inst`` records), ``xfac`` (only
``flagXFac``) and ``tEmi`` (``reScale/reEscale``, a negative power). For those
A carries ``<var>_to_gdx`` = 1 / the factor where the rule applies and 1
elsewhere, so A / it is A in the GDX's units.
"""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

from equilibria.compare.solution import Solution
from equilibria.compare.sources import from_dict, from_gdx
from equilibria.templates.manage.calibration import VARIABLES, gams_cell
from equilibria.templates.manage.data import open_gdx
from equilibria.templates.manage.rescale import RESCALED

SCALES: tuple[str, ...] = ("reScale", "reEscale", "usd")
# the rescale.inc rules that are not a power of the scalars over every record
ON_A: tuple[str, ...] = ("atFmSup", "xfac", "tEmi")


def families(model: Any) -> tuple[str, ...]:
    """The variable families both sides name: the model's, less the lags."""
    return tuple(n for n in model.var_names() if n in VARIABLES)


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
        for name in ON_A:
            rule = RESCALED[name.lower()]
            factor = rule.factor(gdx.scale)
            table: dict[tuple, float] = {}
            for key in model.var_cells(name, next(iter(years))):
                gkey = gams_cell(name, key)
                table[gkey] = 1 / factor if rule.applies(gkey, gdx.member) else 1.0
            params[f"{name}_to_gdx"] = table
    return from_dict(data, period_dim=-1, origin="ManageTemplate", params=params)


def gdx_solution(bau_path: Path, names: Iterable[str]) -> Solution:
    """B: GHA_BaU.gdx's levels of ``names``, both years, with the scalars."""
    return from_gdx(bau_path, period_dim=-1, variables=list(names), params=list(SCALES))
