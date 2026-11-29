"""MANAGE-WB (World Bank), Ghana one-year run (2014 -> 2015), from blocks.

``ManageTemplate`` assembles the block groups of the design's equation
inventory (production, make matrix and trade, final demand, factor markets,
institutions, government and funds, capital, macro and demography) and the
fixed variables no group declares (``ManageInstruments``) into one
single-period model, in GAMS's solve units (GDP = 1e5). The calibration is
GAMS's own, read from ``GHA_BaU.gdx`` (``data.load_bau``, ``calibration``).

The closure is in the free masks (``<var>_free``, GAMS's 2015 bounds), not in
the blocks. A cell no row reads is not a column of GAMS's model (CONVERT lists
only the variables that enter a row); ``period_model`` fixes it at its start,
so the free cells the rows read are exactly the 8,843 core columns of
``gha2015_dict.txt`` (the reporting families of groups L and M, 609 more, are
Task 10: ``include_reporting``).

``default_recipe`` is ``manage_one_year``: 2014 calibrated, not solved; 2015
solved after ``advance_year``, ``start_from_last_year`` and
``unread_from_last_year`` (``steps``).
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import cache
from pathlib import Path
from typing import Any, Literal, cast

import pyomo.environ as pyo
from pydantic import Field, PrivateAttr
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
    PRODUCTION_FAMILIES,
    TRADE_FAMILIES,
    factor_group,
    final_demand_group,
    institution_group,
    macro_group,
    production_group,
    trade_group,
)
from equilibria.templates.manage.blocks.instruments import ManageInstruments
from equilibria.templates.manage.calibration import Calibration, calibrate, gams_cell
from equilibria.templates.manage.data import ManageData, load_bau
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
# identities): 26 families, 583 + 26 = 609 rows of the 9,452. Task 10.
REPORTING_FAMILIES: frozenset[str] = frozenset(
    {
        "e_emiComm", "e_emiFact", "e_emiProd", "e_emiSecA", "e_emiTot", "e_emiGHG",
        "e_emiInv", "e_emiInt", "e_dCarbon", "e_lCovArea", "e_builtUpArea",
        "e_nrgInt", "e_elyInt",
        "e_rgdppc", "e_ggdppc", "e_gdpfc", "e_rgdpfc", "e_pgdpfc", "e_rshrGDP",
        "e_nshrGDP", "e_GdpCompShr", "e_GdpCompShrX", "e_GdpCompShrM", "e_SectTot",
        "e_SectShr", "e_dummy",
    }
)  # fmt: skip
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
    from equilibria.sources import reference

    run = reference(
        "gha_gtap9", "gams", form="mcp", task="baseline", year=2015,
        mcp_solver="nlpec-ipopt",
    )  # fmt: skip
    return run / "GHA_BaU.gdx"


@cache
def _data(path: Path) -> ManageData:
    return load_bau(path)


@cache
def _calibration(path: Path) -> Calibration:
    return calibrate(_data(path))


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


class ManageTemplate(ModelTemplate):
    """MANAGE-WB, Ghana, one year (2014 calibrated, 2015 solved), from blocks."""

    name: str = Field(default="ManageTemplate")
    description: str = Field(default="MANAGE-WB, Ghana one-year baseline (GTAP 9)")
    bau_path: Path = Field(default_factory=_default_bau)
    include_reporting: bool = Field(
        default=False, description="the reporting rows of groups L and M (Task 10)"
    )
    backend: Literal["pyomo"] = Field(default="pyomo")

    _unread: frozenset[Cell] | None = PrivateAttr(default=None)

    def data(self) -> ManageData:
        """GAMS's run, read once per file (solve units)."""
        return _data(Path(self.bau_path))

    def calibration(self) -> Calibration:
        return _calibration(Path(self.bau_path))

    def families(self) -> tuple[str, ...]:
        """The row families of the model."""
        return CORE_FAMILIES

    def create_model(
        self, calibration: Calibration | None = None, overwrite: Sequence[Block] = ()
    ) -> Model:
        if self.include_reporting:
            raise NotImplementedError("the reporting rows (groups L, M) are Task 10")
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
            ManageInstruments(values=inputs["values"], start=inputs["start"]),
        )
        for block in _overwritten(blocks, overwrite):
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

    def _pin_gams_fixed(self, pm: Any) -> None:
        """Fix the cells GAMS holds in the solve year that a block declares free
        over its whole domain (the shifters chixFac*, chiP, lambdaOa: groups A-D
        leave the closure to the template): every cell of ``fixed_2015``, and
        ``lambdaxfac`` off its rows (``lambdaxfac_free``: kill_equ.inc resets
        both of its bounds, so the GDX cannot say, ``data.py``)."""
        fixed = {k.lower(): v for k, v in self.data().fixed_2015.items()}
        cal = self.calibration()
        lam = pm.find_component("lambdaxfac")
        nodes, acts = cal.sets["fpNest"], cal.sets["a"]
        lam_free = cal.values["lambdaxfac_free"]
        for var in pm.component_objects(pyo.Var, active=True):
            cells = fixed.get(var.name.lower(), {})
            for index in var:
                cell = cast("Any", var[index])
                if cell.fixed:
                    continue
                key = tuple(str(k) for k in _key(index))
                held = gams_cell(var.name, key) in cells
                if var is lam:
                    c, a = key
                    held = held or lam_free[nodes.index(c), acts.index(a)] == 0
                if held:
                    cell.setlb(cell.value)
                    cell.setub(cell.value)
                    cell.fix()

    def build(self, periods: Sequence[str], overwrite: Sequence[Block] = ()) -> Any:
        """The base build, with the cells no row reads of THIS build (its own
        ``overwrite``) carried on the reflected model for the start steps."""
        from equilibria.backends.pyomo_periods import PyomoPeriodModel, reflect

        if not overwrite:
            model = super().build(periods)
            cast("Any", model).pyomo.manage_unread = self.unread_cells()
            return model
        single = cast("Any", self.period_model(overwrite))
        reflected = reflect(single, periods)
        reflected.manage_unread = single.manage_unread
        return PyomoPeriodModel(reflected)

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
