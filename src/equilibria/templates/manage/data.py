"""MANAGE's Ghana calibration, read from the recorded GAMS run, in solve units.

The calibration is GAMS's own (design, "Decision: read GAMS's calibrated values
first", and decision 6): ``GHA_BaU.gdx`` of the reference run holds every symbol
after ``inc/cal/rescale.inc``. ``load_bau`` returns its sets, its parameters, the
2014 level of every variable (the calibrated base; GAMS never solves 2014) and
every fixed cell of every year (``lo == up``: the exogenous values and the
calibrated "parameters" that MANAGE declares as fixed variables; ``KILLED_LOWER``
for the cells whose lower bound GAMS removed before writing the GDX). It never
returns a 2015 level of a free cell: those are what the 2015 solve must find,
and only ``gams_levels`` (for the parity tests) reads them.

Names keep the GDX's case, which is the case of the GAMS declaration
(``fppar``, ``xFac`` is ``xfac``), the same as ``gha2015_dict.txt``.

All values are in GAMS's solve units (GDP = 1e5): ``rescale.to_solve_units``
undoes rescale.inc record by record.
"""

from __future__ import annotations

import gzip
import json
import math
import os
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path
from typing import Any

from equilibria.babel.gdx.reader import (
    get_parameters,
    get_sets,
    get_variables,
    read_gdx,
    read_parameter_values,
    read_set_elements,
    read_variable_values,
)
from equilibria.templates.manage.data_checks import check_manage, check_symbols
from equilibria.templates.manage.projection import Projection
from equilibria.templates.manage.rescale import to_solve_units
from equilibria.templates.manage.vintages import has_vintages, split, split_sets

GDX = "GHA_BaU.gdx"
ANY_GDX = "*_BaU.gdx"  # GAMS names it after the region
SAVED = ".json.gz"  # a country built in Python (``save_built``)
BUNDLED_DIR = Path(__file__).resolve().parents[2] / "_bundled" / "manage"
#: Bases shipped in the wheel: name -> the GAMS baseline run it is.
BUNDLED: dict[str, dict[str, Any]] = {
    "gha_gtap9": {
        "form": "mcp", "task": "baseline", "year": 2015, "mcp_solver": "nlpec-ipopt",
    },
    "gha_gtap9_years": {
        "form": "mcp", "task": "baseline", "year": 2030, "mcp_solver": "nlpec-ipopt",
    },
    "gha_gtap9_vintages": {
        "form": "mcp", "task": "baseline", "year": 2030, "mcp_solver": "nlpec-ipopt",
    },
    "cri_gtap9": {
        "form": "mcp", "task": "baseline", "year": 2030, "mcp_solver": "nlpec-ipopt",
    },
}  # fmt: skip
BASE_YEAR = "2014"
GHGS = "GHGs"  # polltype's total of the greenhouse gases
_SCALE_NAMES = ("reScale", "reEscale", "usd", "inScale")

Cells = dict[tuple[str, ...], float]

# Variables whose bounds GAMS kills after each solve and before the GDX is
# written (``inc/solve/kill_equ.inc``, included at run.gms:382 and 397): a cell
# the solve held with ``.fx`` is (lo = -inf, up = level) in GHA_BaU.gdx when its
# lower bound was killed, and is fixed. In GHA only xfd has one (i-ginv in both
# years, iterloop.inc:199; i-CGDS in 2014, :398). ``rrat`` is left out: its lower
# bound is killed too (kill_equ.inc:33), but its upper bound 1 is a real bound
# (Base.inc:1460), not a fixed cell.
KILLED_LOWER = frozenset(
    {
        "xfac",  # kill_equ.inc:33
        "pxfac_pretax", "pxfac", "pa",  # :33
        "xfd", "facty", "rore", "fundpriced", "xs", "xsexp", "st", "xp",  # :34
        "ps", "p", "psexp", "secttot", "oldcap",  # :35
        "pfmsup", "pfmsupd", "pgdpmp",  # :37, flexFactor off
        "interest",  # :39, interest.lo(ts) = -inf
    }
)  # fmt: skip

# lambdaxfac and psExpRel are not listed: kill_equ.inc resets both of their
# bounds (lambdaxfac :28-29; psExpRel :35, ``kill=psExpRel.lo,kill=psExpRel.up``),
# so a cell either fixed shows as (-inf, +inf) and cannot be recovered from the
# GDX (no GHA record is one-sided). Do not guess: lambdaxfac's fixing is
# re-derived by Task 3 from iterloop.inc via ``_lambda_free``; psExpRel's, if
# ever needed, must come from the GAMS source, not the GDX.


def is_fixed(name: str, record: dict[str, float], level: float) -> bool:
    """A GDX variable record the solve held fixed: ``lo == up``, or, where
    ``kill_equ.inc`` removed the lower bound, the upper bound at the level
    (``level`` in solve units, converted from the rescaled GDX level, so
    equal to the never-rescaled bound up to rounding)."""
    if record["lower"] == record["upper"]:
        return True
    return (
        name.lower() in KILLED_LOWER
        and record["lower"] == -math.inf
        and math.isclose(record["upper"], level, rel_tol=1e-12, abs_tol=0.0)
    )


@dataclass(frozen=True)
class MANAGEData:
    """What the calibration may read of the GAMS run (solve units)."""

    sets: dict[str, tuple[tuple[str, ...], ...]]
    params: dict[str, Cells]
    base: dict[str, Cells]  # 2014 level, the year dropped from the key
    fixed: dict[str, Cells]  # fixed cells of both years, the year kept
    scale: dict[str, float]
    path: Path | None = field(default=None, compare=False)  # the GDX it came from
    years: tuple[str, ...] = ("2014", "2015")  # the run's years, the base first
    # the labour productivity (chixFacL) this baseline found for its GDP target,
    # by year: what GAMS's task Simulation holds fixed
    productivity: dict[str, float] = field(default_factory=dict)
    gdp_free: bool = False  # the closure: Baseline, or Simulation (``simulation``)
    # total greenhouse gases (emiGHG("GHGs")) this baseline emits, by year
    ghgs: dict[str, float] = field(default_factory=dict)
    # the level emiGHG("GHGs") is held at, by year (``ghg_target``); empty: free
    ghg_path: dict[str, float] = field(default_factory=dict)
    # your own GDP and population in the place of GAMS's (``projection.project``)
    projection: Projection | None = None

    @property
    def vintages(self) -> bool:
        """Whether capital is old and new (GAMS's ``vintages on``): last year's stays in
        its activity. Otherwise all of it moves freely (``vintages``)."""
        return has_vintages(self.params)

    @property
    def solve_year(self) -> str:
        """The last year GAMS solved. Its fixed cells are the closure: GAMS also
        fixes the stocks of every earlier year once it is solved
        (``iterloop.inc:207-215, 397-400``), which is no closure."""
        return self.years[-1]

    def fixed_in(self, year: str) -> dict[str, Cells]:
        """The cells GAMS holds fixed in ``year``, the year dropped from the key
        (a variable with no fixed cell that year is left out)."""
        out: dict[str, Cells] = {}
        for name, cells in self.fixed.items():
            kept = {k[:-1]: v for k, v in cells.items() if k and k[-1] == year}
            if kept:
                out[name] = kept
        return out

    def simulation(self) -> MANAGEData:
        """These data under the closure of GAMS's task Simulation: real GDP free
        and labour productivity fixed at the baseline's level of each year
        (``model_def.inc:265-276``, ``inical.inc`` ``chixFacL.fx``). Nothing else
        changes."""
        found = self._found(self.productivity)
        fixed = {k: v for k, v in self.fixed.items() if k != "rgdpmp"}
        fixed["chixFacL"] = {(y,): found[y] for y in self.years[1:]}
        return replace(self, fixed=fixed, gdp_free=True)

    def _found(self, levels: dict[str, float]) -> dict[str, float]:
        """``levels``, what a baseline found, for every solved year. A baseline on your
        own projections may stop before the last year: the years after it repeat its
        last level, which only says that the cell is fixed (``advance_year`` refuses to
        solve them)."""
        if self.years[1] not in levels:
            raise ValueError(
                "these data have their own projections, and no baseline yet: run "
                "manage_years on them and pass it as baseline="
            )
        last = levels[max(levels)]
        return {y: levels.get(y, last) for y in self.years[1:]}

    def ghg_target(self, cut: float) -> MANAGEData:
        """These data with total greenhouse gases held below this baseline's, and
        the emission tax that gets there free (``inc/shockFiles/redGhg.inc``):
        year number ``n`` of the run (the base year is 1) emits
        ``1 - cut * n / (years - 2)`` of the baseline. As upstream writes it, the
        first solved year already has two steps and the last goes past ``cut``
        (2014-2030 and ``cut = 0.10``: 1.33% in 2015, 11.33% in 2030)."""
        if not 0 < cut < 1:
            raise ValueError(f"cut = {cut}: a share between 0 and 1 expected")
        steps = len(self.years) - 2
        if steps < 1:
            raise ValueError(
                "an emission target needs data with two solved years or more "
                f"(these go from {self.years[0]} to {self.years[-1]})"
            )
        found = self._found({y: v for y, v in self.ghgs.items() if y != BASE_YEAR})
        path = {
            y: found[y] * (1 - cut * n / steps)
            for n, y in enumerate(self.years, start=1)
            if y != BASE_YEAR
        }
        if min(path.values()) <= 0:
            raise ValueError(f"cut = {cut}: emissions would reach 0 before the end")
        solved = self.years[1:]
        names = {k.lower(): k for k in self.fixed}
        emitters = next(v for k, v in self.sets.items() if k.lower() == "emiflag")
        fixed = {k: dict(v) for k, v in self.fixed.items()}
        for y in solved:
            for key in emitters:
                fixed[names["temi"]].pop((*key, y), None)
            fixed[names["temid0"]].pop((y,), None)
            fixed.setdefault("emiGHG", {})[(GHGS, y)] = path[y]
        reached = {y: v for y, v in path.items() if y in self.ghgs}
        return replace(self, fixed=fixed, ghg_path=reached)

    @property
    def closure_cells(self) -> dict[str, Cells]:
        """The exogenous cells of a solve (``fixed_in(solve_year)``)."""
        return self.fixed_in(self.solve_year)


class _Gdx:
    """One GDX, its sets by lower-case name, and the unit conversion."""

    def __init__(self, path: Path) -> None:
        self.data = read_gdx(path)
        check_symbols(
            path,
            *(
                [s["name"] for s in kind(self.data)]
                for kind in (get_sets, get_parameters, get_variables)
            ),
        )
        self.sets = {
            s["name"]: tuple(read_set_elements(self.data, s["name"]))
            for s in get_sets(self.data)
            if s["dimension"]
        }
        self._members = {k.lower(): frozenset(v) for k, v in self.sets.items()}
        scalars = {p["name"].lower(): p["name"] for p in get_parameters(self.data)}
        self.scale = {
            n: read_parameter_values(self.data, scalars[n.lower()])[()]
            for n in _SCALE_NAMES
        }

    @property
    def years(self) -> tuple[str, ...]:
        """The simulated years (GAMS's ``tt``), the base year first."""
        cells = next(v for k, v in self.sets.items() if k.lower() == "tt")
        years = tuple(sorted(y for (y,) in cells))
        if years[0] != BASE_YEAR or len(years) < 2:
            raise ValueError(f"years {years}: {BASE_YEAR} and a solved year expected")
        return years

    def member(self, set_name: str, part: tuple[str, ...]) -> bool:
        members = self._members.get(set_name.lower())
        if members is None:
            raise KeyError(f"rescale rule names set {set_name!r}, not in the GDX")
        return part in members

    def solve(self, name: str, key: tuple[str, ...], value: float) -> float:
        return to_solve_units(name, key, value, self.scale, self.member)


@cache
def open_gdx(path: Path) -> _Gdx:
    """The GDX of a GAMS run (scales and set members), read once per file."""
    return _Gdx(path)


_open = open_gdx


def load_bau(path: Path) -> MANAGEData:
    """The calibration of the GAMS run in ``path`` (a ``GHA_BaU.gdx``). Wrong data are
    a ``ValueError`` that names each problem (``data_checks``). A country built in Python
    (``manage.build_country``) is read from the file it was saved in."""
    if Path(path).name.endswith(SAVED):
        return _read_built(Path(path))
    gdx = _open(Path(path))
    params = {
        p["name"]: {
            k: gdx.solve(p["name"], k, v)
            for k, v in read_parameter_values(gdx.data, p["name"]).items()
        }
        for p in get_parameters(gdx.data)
    }
    base: dict[str, Cells] = {}
    fixed: dict[str, Cells] = {}
    productivity = dict.fromkeys(gdx.years, 0.0)  # the GDX leaves out zeros
    ghgs: dict[str, float] = {}
    for v in get_variables(gdx.data):
        name = v["name"]
        for key, rec in read_variable_values(gdx.data, name).items():
            level = gdx.solve(name, key, rec["level"])
            if is_fixed(name, rec, level):
                fixed.setdefault(name, {})[key] = level
            if name == "chixFacL" and key[-1] in productivity:
                productivity[key[-1]] = level
            if name == "emiGHG" and key[0] == GHGS:
                ghgs[key[-1]] = level
            if key and key[-1] == BASE_YEAR:
                base.setdefault(name, {})[key[:-1]] = level
    data = MANAGEData(
        split_sets(gdx.sets), split(params), split(base), split(fixed),
        dict(gdx.scale), Path(path), gdx.years,
        productivity, ghgs=ghgs,
    )  # fmt: skip
    check_manage(data, Path(path))
    return data


def save_built(data: MANAGEData, path: Path) -> MANAGEData:
    """Save a calibration that did not come from GAMS, for ``load_bau`` to read. The file
    appears complete or not at all."""
    content = {
        "sets": data.sets,
        "scale": data.scale,
        "years": data.years,
        **{
            kind: {
                name: [[*key, float(value)] for key, value in cells.items()]
                for name, cells in getattr(data, kind).items()
            }
            for kind in ("params", "base", "fixed")
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    half = path.with_name(f"{path.name}.{os.getpid()}")
    half.write_bytes(gzip.compress(json.dumps(content).encode(), mtime=0))
    half.replace(path)
    return replace(data, path=path)


def _read_built(path: Path) -> MANAGEData:
    content = json.loads(gzip.decompress(path.read_bytes()))
    cells: dict[str, Any] = {
        kind: {
            name: {tuple(key): value for *key, value in rows}
            for name, rows in content[kind].items()
        }
        for kind in ("params", "base", "fixed")
    }
    data = MANAGEData(
        sets={k: tuple(tuple(e) for e in v) for k, v in content["sets"].items()},
        scale=content["scale"], years=tuple(content["years"]), path=path, **cells,
    )  # fmt: skip
    check_manage(data, path)
    return data


def gams_levels(path: Path, year: str) -> dict[str, Cells]:
    """Every variable's level in ``year`` (solve units, the year dropped), free
    cells included. For the parity tests only; the calibration never calls it."""
    gdx = _open(Path(path))
    out: dict[str, Cells] = {}
    for v in get_variables(gdx.data):
        name = v["name"]
        for key, rec in read_variable_values(gdx.data, name).items():
            if key and key[-1] == year:
                out.setdefault(name, {})[key[:-1]] = gdx.solve(name, key, rec["level"])
    return split(out)


def bundled_gdx(name: str) -> Path:
    """The baseline GDX of bundled base ``name``: the wheel's copy, else the
    recorded GAMS run of the repository ``data/`` folder."""
    if name not in BUNDLED:
        raise FileNotFoundError(
            f"MANAGE base {name!r} not found: the bundled bases are "
            f"{', '.join(BUNDLED)}; or pass a {GDX} file or a folder holding one"
        )
    gdx = f"{name[:3].upper()}_BaU.gdx"
    wheel = BUNDLED_DIR / name / gdx
    if wheel.is_file():
        return wheel
    from equilibria.sources import reference

    return reference(name, "gams", **BUNDLED[name]) / gdx


def load_manage(source: str | os.PathLike = "gha_gtap9") -> MANAGEData:
    """MANAGE's calibration from a GAMS baseline run: a bundled base
    (Ghana, ``"gha_gtap9"``: 2014 and 2015, ``"gha_gtap9_years"``: every year to
    2030, ``"gha_gtap9_vintages"``: the same with old and new capital; Costa Rica,
    ``"cri_gtap9"``: every year to 2030), the ``<REGION>_BaU.gdx``
    of a run, a folder holding one, or the file of ``build_country``. A missing file is a ``FileNotFoundError``
    that names the folder and the file."""
    name = os.fspath(source)
    path = Path(name)
    if path.is_dir():
        found = sorted(path.glob(ANY_GDX))
        if len(found) != 1:
            raise FileNotFoundError(
                f"{path} has {len(found) or 'no'} {ANY_GDX} files, as {GDX} "
                "(one is needed to load MANAGE)"
            )
        path = found[0]
    elif not path.is_file():
        path = bundled_gdx(name)
    return _load(path.resolve())


@cache
def _load(path: Path) -> MANAGEData:
    return load_bau(path)
