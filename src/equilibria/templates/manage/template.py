"""MANAGE-WB (World Bank), Ghana from 2014, one year at a time, from blocks.

``MANAGE`` assembles the block groups of the design's equation
inventory (production, make matrix and trade, final demand, factor markets,
institutions, government and funds, capital, macro and demography) and the
fixed variables no group declares (``ManageInstruments``) into one
single-period model, in GAMS's solve units (GDP = 1e5), and with
``include_reporting`` (the default) the reporting groups: emissions, land cover
and the reporting identities (groups L and M). The calibration is GAMS's own,
read from ``GHA_BaU.gdx`` (``data.load_bau``, ``calibration``).

The closure is in the free masks (``<var>_free``, GAMS's 2015 bounds), not in
the blocks. A cell no row reads is not a column of GAMS's model (CONVERT lists
only the variables that enter a row); ``period_model`` fixes it at its start,
so the free cells the rows read are exactly the 9,452 columns of
``gha2015_dict.txt`` (the 8,843 core columns without ``include_reporting``:
the reporting families of groups L and M are 609 rows and columns that no core
row reads, so the core alone is square too).

``default_recipe`` is ``manage_one_year``: 2014 calibrated, not solved; 2015
solved after ``advance_year``, ``start_from_last_year`` and
``unread_from_last_year`` (``steps``).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import replace
from functools import cache
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pyomo.environ as pyo
from pydantic import Field, PrivateAttr, model_validator
from pyomo.core.expr.visitor import identify_variables

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.core.recipe import Recipe
from equilibria.core.sets import Set as ESet
from equilibria.model import Model
from equilibria.templates.base import ModelTemplate
from equilibria.templates.manage.blocks import (
    FACTOR_FAMILIES,
    FINAL_DEMAND_FAMILIES,
    INSTITUTION_FAMILIES,
    MACRO_GROUP_FAMILIES,
    ONE_CAPITAL_FAMILIES,
    PRODUCTION_FAMILIES,
    REPORTING_GROUP_FAMILIES,
    TRADE_FAMILIES,
    VINTAGE_FAMILIES,
    factor_group,
    final_demand_group,
    institution_group,
    macro_group,
    production_group,
    reporting_group,
    trade_group,
    vintage_group,
)
from equilibria.templates.manage.blocks.emission_tax import (
    EMISSION_TAX_FAMILIES,
    ManageEmissionTax,
)
from equilibria.templates.manage.blocks.instruments import ManageInstruments
from equilibria.templates.manage.blocks.macro import ManageMacroNoGovShare
from equilibria.templates.manage.calibration import (
    Calibration,
    calibrate,
    gams_cell,
)
from equilibria.templates.manage.closure import MANAGEClosureConfig
from equilibria.templates.manage.data import MANAGEData, bundled_gdx, load_bau
from equilibria.templates.manage.projection import Projection, apply
from equilibria.templates.manage.recipe import manage_one_year

Cell = tuple[str, tuple]

# The row families of the core (groups A-K of the design), in block order.
CORE_FAMILIES: tuple[str, ...] = (
    *PRODUCTION_FAMILIES,
    *TRADE_FAMILIES,
    *FINAL_DEMAND_FAMILIES,
    *FACTOR_FAMILIES,
    *INSTITUTION_FAMILIES,
    *MACRO_GROUP_FAMILIES,
)

# Groups L and M of the design (emissions and land cover, reporting
# identities): 26 families, 583 + 26 = 609 rows of the 9,452.
REPORTING_FAMILIES: frozenset[str] = frozenset(REPORTING_GROUP_FAMILIES)
# ... and the column families they pair with (design, "Why 167 equation blocks
# fill 136 variable blocks": e_emiProd.emiXP, e_builtUpArea.lCovArea).
REPORTING_COLUMNS: frozenset[str] = frozenset(
    {
        "emiComm", "emiFact", "emiXP", "emiSecA", "emiTot", "emiGHG", "emiInv",
        "emiInt", "dCarbon", "lCovArea", "nrgInt", "elyInt",
        "rgdppc", "ggdppc", "gdpfc", "rgdpfc", "pgdpfc", "rshrGDP", "nshrGDP",
        "GdpCompShr", "SectTot", "SectShr", "dummy",
    }
)  # fmt: skip


def _default_bau() -> Path:
    """The bundled base's baseline GDX (the wheel's copy, else ``data/``)."""
    return bundled_gdx("gha_gtap9")


Hold = tuple[tuple[str, tuple[str, ...]], ...]


@cache
def _data(
    path: Path,
    hold: Hold = (),
    gdp_free: bool = False,
    cut: float | None = None,
    projection: Projection | None = None,
) -> MANAGEData:
    data = load_bau(path)
    if projection is not None:
        data = apply(data, projection)
    if gdp_free:
        data = data.simulation()
    if cut is not None:
        data = data.ghg_target(cut)
    return _held(data, hold) if hold else data


@cache
def _calibration(
    path: Path,
    hold: Hold = (),
    gdp_free: bool = False,
    cut: float | None = None,
    projection: Projection | None = None,
) -> Calibration:
    return calibrate(_data(path, hold, gdp_free, cut, projection))


def _held(data: MANAGEData, hold: Hold) -> MANAGEData:
    """``data`` with the ``hold`` cells (``(var, key)``, Python's key) fixed in
    the solve year, at their base level: a shock file's ``.fx`` on a cell the
    baseline leaves free. The level is a placeholder; the year steps set it."""
    by_lower = {k.lower(): k for k in data.fixed}
    fixed = {k: dict(v) for k, v in data.fixed.items()}
    for var, key in hold:
        name = by_lower.get(var.lower(), var)
        cells = fixed.setdefault(name, {})
        gkey = gams_cell(var, key)
        cells[(*gkey, data.solve_year)] = data.base.get(name, {}).get(gkey, 0.0)
    return replace(data, fixed=fixed)


def _overwritten(blocks: Sequence[Block], overwrite: Sequence[Block]) -> list[Block]:
    """``blocks`` with each overwrite block in place of the one with its name
    (ADR-0004)."""
    by_name = {b.name: b for b in overwrite}
    stray = sorted(set(by_name) - {b.name for b in blocks})
    if stray:
        raise ValueError(
            f"@overwrite block(s) {', '.join(stray)} match no block of the template"
        )
    return [by_name.get(b.name, b) for b in blocks]


def _key(index: Any) -> tuple:
    if index is None:
        return ()
    return index if isinstance(index, tuple) else (index,)


def _read_by_rows(pm: Any, period: str | None = None) -> set[int]:
    """``id`` of every variable cell an active row reads (of ``period``, the
    last index of a reflected row, when given)."""
    seen: set[int] = set()
    for con in pm.component_objects(pyo.Constraint, active=True):
        for index in con:
            row = con[index]
            if not row.active:
                continue
            if period is not None and _key(index)[-1] != period:
                continue
            for v in identify_variables(row.body, include_fixed=False):
                seen.add(id(v))
    return seen


class MANAGE(ModelTemplate):
    """MANAGE-WB, Ghana: 2014 calibrated, then each year solved from the last."""

    name: str = Field(default="MANAGE")
    description: str = Field(default="MANAGE-WB, Ghana one-year baseline (GTAP 9)")
    bau_path: Path = Field(default_factory=_default_bau)
    include_reporting: bool = Field(
        default=True, description="the reporting rows of groups L and M"
    )
    hold: Hold = Field(
        default=(),
        description="cells fixed in the solve year that GAMS's baseline leaves "
        "free, (var, key): a shock's closure (shocks.hold_cells)",
    )
    backend: Literal["pyomo", "family"] = Field(
        default="pyomo", description="'family': JAX arrays, no Pyomo model"
    )
    dataset: MANAGEData | None = Field(
        default=None, description="loaded data (load_manage): its GDX is bau_path"
    )
    projection: Projection | None = Field(
        default=None, description="your GDP and population (project): the dataset's"
    )
    closure: MANAGEClosureConfig | None = Field(
        default=None, description="the baseline, holding a shock's cells (its hold)"
    )

    _unread: frozenset[Cell] | None = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _one_source_each(self) -> MANAGE:
        if self.dataset is not None:
            if self.dataset.path is None:
                raise ValueError(
                    "MANAGE(dataset=...): data without its GDX path (use load_manage)"
                )
            self.bau_path = self.dataset.path
            self.projection = self.dataset.projection
        if self.closure is not None and self.closure.hold and self.hold:
            raise ValueError(
                "MANAGE: hold= and a closure that holds cells were both given; "
                "pass the closure only (ClosureConfig.baseline().holding(shock, data))"
            )
        if self.ghg_cut() is not None and not self.include_reporting:
            raise ValueError(
                "MANAGE: an emission target needs the emission rows (include_reporting)"
            )
        return self

    def held(self) -> Hold:
        """The cells held in the solve year: the closure's, else ``hold``."""
        if self.closure is not None and self.closure.hold:
            return tuple(self.closure.hold)
        return tuple(self.hold)

    def gdp_free(self) -> bool:
        """Whether the closure is GAMS's task Simulation."""
        return self.closure is not None and self.closure.closure == "simulation"

    def data(self) -> MANAGEData:
        """GAMS's run, read once per file (solve units)."""
        return _data(*self._source())

    def calibration(self) -> Calibration:
        return _calibration(*self._source())

    def _source(self) -> tuple[Path, Hold, bool, float | None, Projection | None]:
        return (
            Path(self.bau_path), self.held(), self.gdp_free(), self.ghg_cut(),
            self.projection,
        )  # fmt: skip

    def ghg_cut(self) -> float | None:
        """The closure's cut of greenhouse gases (``ghg_target``), if any."""
        return self.closure.ghg_cut if self.closure is not None else None

    def families(self) -> tuple[str, ...]:
        """The row families of the model."""
        if self.data().vintages:
            kept = (f for f in self._families() if f not in ONE_CAPITAL_FAMILIES)
            return (*kept, *VINTAGE_FAMILIES)
        return self._families()

    def _families(self) -> tuple[str, ...]:
        if self.ghg_cut() is not None:
            return (*CORE_FAMILIES, *REPORTING_GROUP_FAMILIES, *EMISSION_TAX_FAMILIES)
        if self.include_reporting:
            return (*CORE_FAMILIES, *REPORTING_GROUP_FAMILIES)
        return CORE_FAMILIES

    def create_model(
        self, calibration: Calibration | None = None, overwrite: Sequence[Block] = ()
    ) -> Model:
        cal = calibration or self.calibration()
        model = Model(name=self.name, description=self.description)
        model.add_sets([ESet(name=k, elements=v) for k, v in cal.sets.items()])
        inputs = cal.block_inputs()
        blocks = (
            *production_group(cal),
            *trade_group(cal),
            *final_demand_group(cal),
            *factor_group(cal),
            *institution_group(cal),
            *macro_group(cal),
            *vintage_group(cal),
            *(reporting_group(cal) if self.include_reporting else ()),
            ManageInstruments(values=inputs["values"], start=inputs["start"]),
            *(
                (ManageEmissionTax(values=inputs["values"], start=inputs["start"]),)
                if self.ghg_cut() is not None
                else ()
            ),
        )
        # a closure that fixes every government share drops e_rshrGDPGov, as
        # GAMS drops a row whose .range is 0 (model.inc:3328); a user's
        # overwrite of ManageMacro still wins
        auto: tuple[Block, ...] = ()
        if not np.any(inputs["values"]["rshrGDPGov_rows"]):
            auto = (
                ManageMacroNoGovShare(values=inputs["values"], start=inputs["start"]),
            )
        for block in _overwritten(blocks, (*auto, *overwrite)):
            model.add_block(block)
        model.check_uses()
        return model

    def period_model(self, overwrite: Sequence[Block] = ()) -> pyo.ConcreteModel:
        """The single-period Pyomo model at the calibrated base. A cell the
        blocks hold (``lb == ub``: GAMS's ``.fx``) is fixed, so the run machinery
        sees it as exogenous; a free cell no row reads is fixed at its start,
        both bounds included: GAMS's model has no such column."""
        backend = PyomoBackend()
        backend.build(self.create_model(overwrite=overwrite))
        pm = backend.pyomo_model
        assert pm is not None  # PyomoBackend.build populates pyomo_model
        for var in pm.component_objects(pyo.Var, active=True):
            for index in var:
                cell = cast("Any", var[index])
                if cell.lb is not None and cell.lb == cell.ub:
                    cell.fix(cell.lb)
        self._pin_gams_fixed(pm)
        read = _read_by_rows(pm)
        unread: set[Cell] = set()
        for var in pm.component_objects(pyo.Var, active=True):
            for index in var:
                cell = cast("Any", var[index])
                if cell.fixed or id(cell) in read:
                    continue
                cell.setlb(cell.value)
                cell.setub(cell.value)
                cell.fix()
                unread.add((var.name, tuple(str(k) for k in _key(index))))
        cast("Any", pm).manage_unread = frozenset(
            unread
        )  # per build, never on the template
        return pm

    def _gams_holds(self) -> Callable[[str, tuple], bool]:
        """``held(name, key)``: whether GAMS holds the cell in the solve year
        (``_pin_gams_fixed``)."""
        fixed = {k.lower(): v for k, v in self.data().closure_cells.items()}
        cal = self.calibration()
        nodes, acts = cal.sets["fpNest"], cal.sets["a"]
        lam_free = cal.values["lambdaxfac_free"]

        def held(name: str, key: tuple) -> bool:
            if gams_cell(name, key) in fixed.get(name.lower(), {}):
                return True
            if name not in ("lambdaxfac", "lambdaxfacNew"):
                return False
            c, a = key
            return bool(lam_free[nodes.index(c), acts.index(a)] == 0)

        return held

    def _pin_gams_fixed(self, pm: Any) -> None:
        """Fix the cells GAMS holds in the solve year that a block declares free
        over its whole domain (the shifters chixFac*, chiP, lambdaOa: groups A-D
        leave the closure to the template): every cell of ``closure_cells``, and
        ``lambdaxfac`` off its rows (``lambdaxfac_free``: kill_equ.inc resets
        both of its bounds, so the GDX cannot say, ``data.py``)."""
        held = self._gams_holds()
        for var in pm.component_objects(pyo.Var, active=True):
            for index in var:
                cell = var[index]
                if cell.fixed:
                    continue
                if held(var.name, tuple(str(k) for k in _key(index))):
                    cell.setlb(cell.value)
                    cell.setub(cell.value)
                    cell.fix()

    def build(self, periods: Sequence[str], overwrite: Sequence[Block] = ()) -> Any:
        """The base build, with the cells no row reads of THIS build (its own
        ``overwrite``) carried on the reflected model for the start steps."""
        if self.backend == "family":
            from equilibria.templates.manage.family import build_family

            return build_family(
                self.create_model(overwrite=overwrite),
                tuple(periods),
                self._gams_holds(),
            )
        from equilibria.backends.pyomo_periods import PyomoPeriodModel, reflect

        if not overwrite:
            model = cast("Any", super().build(periods))
            model.manage_unread = model.pyomo.manage_unread = self.unread_cells()
            return model
        single = cast("Any", self.period_model(overwrite))
        reflected = reflect(single, periods)
        reflected.manage_unread = single.manage_unread
        out = cast("Any", PyomoPeriodModel(reflected))
        out.manage_unread = single.manage_unread
        return out

    def unread_cells(self, pyomo_model: Any = None) -> frozenset[Cell]:
        """The cells ``period_model`` fixed because no row reads them, in the
        given build (the Pyomo model it returned). With none, in a default
        build of its own, made once."""
        if pyomo_model is None:
            if self._unread is None:
                self._unread = self.unread_cells(self.period_model())
            return self._unread
        return cast("frozenset[Cell]", pyomo_model.manage_unread)

    def free_read(self, model: Any, period: str) -> set[Cell]:
        """The free cells of ``period`` an active row of ``period`` reads: the
        columns the solver gets."""
        read = _read_by_rows(model.pyomo, period)
        out: set[Cell] = set()
        for var in model.pyomo.component_objects(pyo.Var, active=True):
            for index in var:
                cell = var[index]
                if id(cell) in read and not cell.fixed:
                    out.add((var.name, tuple(str(k) for k in _key(index)[:-1])))
        return out

    def default_recipe(self) -> Recipe:
        return manage_one_year()
