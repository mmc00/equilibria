"""RunGTAP's GTAPCOUR (GEMPACK TABLO ``gtapcour.tab``) as a levels template.

GTAP 6.1 with a Cournot oligopoly, increasing returns to scale and entry, on
gtap6's blocks (design, "Template on gtap6's blocks"): gtap6's stack, its
``TaxWedges`` replaced by ``SupplyPrices`` (``@overwrite``, SUPPLYPRICES on
oligopoly cells), and three more blocks: the shared ``Cournot``,
``PerceivedElasticity`` and ``TaxRatio``. Base, check and the shock walked in
K step periods with gtap6's three Divisia rows (``gtapcour_path``); the
shock moves by equal amounts of its level per step, as GEMSIM moves it
(``steps.apply_shock_levels``), not gtap6's equal ratios.

Closures: the six recorded ones (``cmf.CLOSURES``), read with the shock from a
GEMSIM ``run.cmf``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

from pydantic import Field, PrivateAttr, field_validator

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.competition import Cournot
from equilibria.core.recipe import KindPlan, Period, Recipe, Solver
from equilibria.core.steps import freeze_other_periods, seed_from_prior
from equilibria.model import Model
from equilibria.templates.gtap6 import template as gtap6
from equilibria.templates.gtap6.recipe import newton_by_backend
from equilibria.templates.gtap6.steps import (
    divisia_carry,
    extrapolate_from_priors,
    solved,
)
from equilibria.templates.gtapcour.blocks import (
    PerceivedElasticity,
    SupplyPrices,
    TaxRatio,
)
from equilibria.templates.gtapcour.calibration import calibrate
from equilibria.templates.gtapcour.closure import GtapcourClosureConfig
from equilibria.templates.gtapcour.cmf import (
    Cell,
    Closure,
    GtapcourRun,
    closure_cells,
    load_run,
)
from equilibria.templates.gtapcour.data import GtapcourData, load_gtapcour
from equilibria.templates.gtapcour.steps import apply_shock_levels

# GEMPACK exogenous variable -> levels variable, beyond gtap6's
COURNOT_LEVELS: dict[str, str] = {
    "oscale": "OSCALE", "mkupslack": "MKUPSLACK", "entryslack": "ENTRYSLACK",
    "firms": "FIRMS", "del_ttaxr": "DEL_TTAXR",
}  # fmt: skip


def cournot_block(**own: Any) -> Cournot:
    """The shared Cournot block on GTAPCOUR's oligopoly cells: it reads gtap6's
    output ``QO``, the ``DELAST`` of ``PerceivedElasticity`` and frees the
    output shifter ``AOALL`` (O_SCALE)."""
    return Cournot(sector_set="OLIG", region_set="REG", output="QO",
                   elasticity="DELAST", productivity="AOALL", **own)  # fmt: skip


def levels_cell(var: str, index: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """The levels cell of an exogenous TABLO cell."""
    if var in COURNOT_LEVELS:
        return COURNOT_LEVELS[var], index
    return gtap6.levels_cell(var, index)


def levels_shock(shocks: Mapping[str, Mapping[tuple[str, ...], float]]) -> dict:
    """A cmf's shocks (``{GEMPACK var: {cell: pct}}``) as levels cells; cells
    shocked by 0 are left out (the multilateral runs list 64 of them)."""
    out: dict[str, dict[tuple, float]] = {}
    for var, cells in shocks.items():
        for index, pct in cells.items():
            if pct == 0:
                continue
            name, key = levels_cell(var, index)
            out.setdefault(name, {})[key] = pct
    return out


# shifters whose shock on an oligopoly cell breaks O_SCALE's levels row (it
# assumes AO = AOALL and value added per unit of output moved only by AO)
OLIG_SHIFTERS: tuple[str, ...] = ("AOSEC", "AOREG", "AVASEC", "AVAREG")


def refuse_shock(shock: Mapping[str, Any], olig: Sequence[str]) -> None:
    """Raise on a shock GTAPCOUR's levels rows do not hold for: OSCALE or
    MKUPSLACK (``Cournot.refuse_shocks``), and an output or value-added
    shifter on an oligopoly sector (every region has one)."""
    cournot_block().refuse_shocks(shock)
    olig_set = frozenset(olig)
    for name in OLIG_SHIFTERS:
        for key in shock.get(name) or {}:
            k = key if isinstance(key, tuple) else (key,)
            if name.endswith("REG") or k[0] in olig_set:
                raise ValueError(
                    f"gtapcour: a shock on {name}{k} reaches an oligopoly cell; "
                    "O_SCALE's levels row assumes it stays at 1"
                )


def apply_shock(ctx: Any) -> None:
    """GTAPCOUR's guard (``refuse_shock``), then the shock on GEMSIM's path:
    equal amounts of the level per step (``steps.apply_shock_levels``)."""
    refuse_shock(ctx.shock, ctx.template.calibration().sets["OLIG"])
    apply_shock_levels(ctx)


def gtapcour_path(
    steps: int = 4, solver: Solver | None = None, extrapolate: bool = False
) -> Recipe:
    """gtap6's path recipe (``gtap6_path``) with GTAPCOUR's shock step:
    the guard, then the shock in equal amounts of its level per step.
    ``extrapolate`` starts each step from the steps before it
    (``extrapolate_from_priors``; the Hermite path)."""
    if steps < 1:
        raise ValueError("steps must be at least 1")
    solve = solver or newton_by_backend()
    return Recipe(
        periods=(
            Period("base", "calibrate"),
            Period("check", "replicate"),
            *(Period(f"step_{k}", "shock") for k in range(1, steps + 1)),
        ),
        plans={
            "calibrate": KindPlan(before=(freeze_other_periods,)),
            "replicate": KindPlan(
                before=(freeze_other_periods, seed_from_prior, divisia_carry),
                after=(solved,),
                solver=solve,
            ),
            "shock": KindPlan(
                before=(
                    freeze_other_periods,
                    seed_from_prior,
                    *((extrapolate_from_priors,) if extrapolate else ()),
                    divisia_carry,
                    apply_shock,
                ),  # fmt: skip
                after=(solved,),
                solver=solve,
            ),
        },
    )


class Gtapcour(gtap6.Gtap6):
    """RunGTAP's GTAPCOUR as a levels blocks template (``gtapcour_28x3``; the
    six recorded closures). ``cournot_data()`` is the base with the Cournot
    headers (what ``load_gtapcour`` returns); the inherited ``data()`` is
    gtap6's part of it."""

    name: str = Field(default="Gtapcour")
    description: str = Field(default="RunGTAP GTAPCOUR: GTAP 6.1 with Cournot (levels)")
    dataset: str | Path | GtapcourData = Field(  # ty: ignore[incompatible-attribute-override]  # subclass narrows the pydantic field type
        default="gtapcour_28x3",
        description="a bundled base, a data/ dataset or a folder (load_gtapcour); "
        "a loaded GtapcourData is taken by its folder",
    )
    closure: Closure | GtapcourClosureConfig | frozenset[Cell] = Field(  # ty: ignore[incompatible-attribute-override]  # subclass narrows the pydantic field type
        default="enfenr",
        description="one of cmf.CLOSURES, by name or as a config, or a Command "
        "file's exogenous cells",
    )
    backend: Literal["pyomo", "family"] = Field(
        default="pyomo",
        description="pyomo, or family (JAX: the arrays of the blocks, no Pyomo model)",
    )
    _cal: Any = PrivateAttr(default=None)

    @field_validator("closure", mode="before")
    @classmethod
    def _closure_by_name(cls, value: Any) -> Any:
        return value.closure if isinstance(value, GtapcourClosureConfig) else value

    @property
    def closure_name(self) -> Closure:  # ty: ignore[incompatible-property-override]  # gtapcour closure names differ from gtap6
        """One of ``cmf.CLOSURES`` (the validator stores a config by its name);
        a closure given as cells has no name."""
        if not isinstance(self.closure, str):
            raise ValueError(f"gtapcour: {self._closure_label()} has no name")
        return self.closure

    @field_validator("dataset", mode="before")
    @classmethod
    def _data_by_folder(cls, value: Any) -> Any:
        if isinstance(value, GtapcourData):
            folder = value.base.folder
            if folder is None or value is not load_gtapcour(folder):
                raise ValueError(
                    "gtapcour: this GtapcourData was built or edited after load(); "
                    "the template reads its base from the folder, so write the "
                    "base to a folder and pass that folder"
                )
            return folder
        return value

    def cournot_data(self) -> GtapcourData:
        """The base of ``dataset`` (``load_gtapcour``)."""
        assert not isinstance(
            self.dataset, GtapcourData
        )  # the validator took its folder
        return load_gtapcour(self.dataset)

    def calibration(self) -> Any:
        if self._cal is None:
            self._cal = calibrate(self.cournot_data())
        return self._cal

    def create_model(
        self, calibration: Any = None, overwrite: Sequence[Block] = ()
    ) -> Model:
        cal = calibration or self.calibration()
        own: dict[str, Any] = {"values": cal.values, "start": dict(cal.base)}
        prices = SupplyPrices(olig=tuple(cal.sets["OLIG"]), **own)
        model = super().create_model(calibration=cal, overwrite=(prices, *overwrite))
        for blk in (PerceivedElasticity(**own), cournot_block(**own), TaxRatio(**own)):
            model.add_block(blk)
        return model

    def period_model(self, overwrite: Sequence[Block] = ()) -> Any:
        """The single-period model at the calibrated base: the closure's
        exogenous cells fixed, the Divisia carry cells fixed, then the
        zero-data cells. Raises unless the free cells and the rows are as
        many."""
        cal = self.calibration()
        backend = PyomoBackend()
        backend.build(self.create_model(calibration=cal, overwrite=overwrite))
        pm = cast("Any", backend.pyomo_model)
        for var, index in sorted(closure_cells(self._closure(), cal.raw["cournot"])):
            name, key = levels_cell(var, index)
            gtap6._fix(pm, name, key)
        for name in gtap6.CARRY:
            comp = pm.find_component(name)
            for k in comp:
                comp[k].fix()
        gtap6.fix_zero_data_cells(pm, cal)
        free, rows = gtap6.count_free_and_rows(pm)
        if free != rows:
            raise ValueError(
                f"{self.dataset} {self._closure_label()}: {free} free, {rows} rows"
            )
        return pm

    def build(self, periods: Sequence[str], overwrite: Sequence[Block] = ()) -> Any:
        """A fresh model with ``periods``: Pyomo's or, on the family backend,
        the blocks' arrays recorded anew on every call with the cells
        ``period_model`` fixes, in its order (gtap6's ``build_family``). A
        closure cell with an empty index on a variable with a domain
        (``cgdslack``) is the whole variable, as Pyomo's ``fix()``."""
        if self.backend != "family":
            return super().build(periods, overwrite)
        from equilibria.templates.gtap6.family import build_family

        cal = self.calibration()
        model = self.create_model(calibration=cal, overwrite=overwrite)
        cells = [levels_cell(var, index)
                 for var, index in sorted(closure_cells(self._closure(), cal.raw["cournot"]))]  # fmt: skip
        whole = [name for name, key in cells
                 if not key and model.get_variable(name).domains]  # fmt: skip
        closure = [(name, key, None) for name, key in cells
                   if key or not model.get_variable(name).domains]  # fmt: skip
        fixes, drops = gtap6.zero_data_cells(cal)
        return build_family(model, tuple(periods), closure, (*whole, *gtap6.CARRY),
                            fixes, drops)  # fmt: skip

    def _closure(self) -> Closure | frozenset[Cell]:
        """A name or a Command file's cells (the validator took a config's name)."""
        assert not isinstance(self.closure, GtapcourClosureConfig)
        return self.closure

    def _closure_label(self) -> str:
        closure = self._closure()
        if isinstance(closure, str):
            return closure
        return f"command-file closure ({len(closure)} cells)"

    def default_recipe(self) -> Recipe:
        from equilibria.templates.gtap6.recipe import (
            newton_family_relative,
            newton_relative,
        )

        family = self.backend == "family"
        solver = newton_family_relative() if family else newton_relative()
        return gtapcour_path(steps=4, solver=solver)


def run_exercise(
    dataset: str | Path,
    experiment: str,
    steps: int = 4,
    solver: Any = None,
    backend: Literal["pyomo", "family"] = "pyomo",
    run: GtapcourRun | None = None,
    extrapolate: bool = False,
) -> Any:
    """The recorded run ``experiment`` of ``dataset`` (closure and shock from
    its ``run.cmf``), the shock walked in ``steps`` periods, on ``backend``
    (its default solver unless ``solver`` is given). Returns the ``Exercise``
    after ``run()``. A dataset given as a folder needs its
    ``run`` (``cmf.read_cmf_run``). ``extrapolate`` as ``gtapcour_path``."""
    from equilibria.core.exercise import Exercise

    if run is None:
        if not isinstance(dataset, str):
            raise ValueError(
                f"{dataset}: a dataset folder needs its run (read_cmf_run)"
            )
        run = load_run(dataset, experiment)
    template = Gtapcour(
        dataset=dataset, closure=run.closure or run.exogenous, backend=backend
    )
    if solver is None and backend == "family":
        from equilibria.templates.gtap6.recipe import newton_family_relative

        solver = newton_family_relative()
    ex = Exercise(template, gtapcour_path(steps=steps, solver=solver,
                                          extrapolate=extrapolate),
                  shock=levels_shock(run.shocks))  # fmt: skip
    ex.run()
    return ex
