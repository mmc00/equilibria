"""Horridge and Pearson's SIMPLE (GEMPACK TABLO) as a levels template.

The model is the system of 20 linearized equations (ADR-0013, CESTree) solved at
levels with zero objective (Pyomo NLP) or as a leveled system (family backend).
Base: calibrated point where zero profit is exact (prices 1). Check: perturbed
to match GEMSIM's check period (a replication test). Shock: exercise's shocks applied.

Closures: fixcap (capital quantity fixed per industry) or mobcap (capital price
adjustment; factor income conserved).

Data: one of the recorded GEMSIM runs (``data/horridge_simple*``) with cmf closure
and shock; results in ``sl4dump.har`` (cumulative levels).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Literal, cast

import pyomo.environ as pyo
from pydantic import Field

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.production import CESTree
from equilibria.blocks.trade import AgentPrices
from equilibria.core import Set
from equilibria.core.period_model import PeriodModel
from equilibria.core.recipe import Recipe
from equilibria.model import Model
from equilibria.templates.base import ModelTemplate
from equilibria.templates.horridge_simple.blocks import (
    Absorption,
    ExportDemand,
    FactorMarkets,
    GoodsMarkets,
    NationalAccounts,
    NumeraireExchangeRate,
    SourcePrices,
)
from equilibria.templates.horridge_simple.calibration import calibrate
from equilibria.templates.horridge_simple.data import load_simple
from equilibria.templates.horridge_simple.recipe import simple_static

# the exogenous variables that a closure fixes (instruments: a shock changes them)
INSTRUMENTS: tuple[str, ...] = (
    "afac",
    "ffac",
    "fqexp",
    "ftot",
    "pfimp",
    "phi",
    "xfac_i",
    "ffac_i",
)


def _overwritten(blocks: Sequence[Block], overwrite: Sequence[Block]) -> list[Block]:
    """``blocks`` with each overwrite block in place of the one with its name."""
    by_name = {b.name: b for b in overwrite}
    stray = sorted(set(by_name) - {b.name for b in blocks})
    if stray:
        raise ValueError(
            f"@overwrite block(s) {', '.join(stray)} match no block of the template "
            f"({', '.join(b.name for b in blocks)})"
        )
    return [by_name.get(b.name, b) for b in blocks]


class HorridgeSimple(ModelTemplate):
    """Horridge and Pearson's SIMPLE (Structural Improvement and Modernisation
    of Policies for Large Economies) as a levels blocks template.

    Data is from a GEMSIM result of ``horridge_simple``, ``horridge_simple_d050``,
    or ``horridge_simple_d100`` (5, 50, 100 sectors). The base point is calibrated
    at prices 1; the check period replicates GEMSIM; the shock period applies
    the recorded shocks under the recorded closure (fixcap or mobcap).
    """

    name: str = Field(default="HorridgeSimple")
    description: str = Field(default="Horridge–Pearson's SIMPLE (TABLO blocks)")
    dataset: str = Field(
        default="horridge_simple",
        description="Data folder: horridge_simple, horridge_simple_d050, or horridge_simple_d100",
    )
    backend: Literal["pyomo", "family"] = Field(
        default="pyomo",
        description="pyomo, or family (JAX: the blocks' arrays, no Pyomo model)",
    )

    def calibration(self) -> Any:  # Calibration dataclass
        return calibrate(load_simple(self.dataset))

    def __repr__(self) -> str:
        data = load_simple(self.dataset)
        return (
            f"{self.__class__.__name__}("
            f"{len(data.coms)} commodities, {len(data.inds)} industries, "
            f"{len(data.locusr)} local users, {len(data.facs)} factors)"
        )

    def create_model(
        self, calibration: Any = None, overwrite: Sequence[Block] = ()
    ) -> Model:
        """The SIMPLE model: sets, blocks, and calibrated parameters and base point."""
        cal = calibration or self.calibration()
        data = cal.data
        model = Model(name=self.name, description=self.description)

        # Sets: COM (commodities), IND (industries), SRC (sources dom/imp),
        # FAC (factors), LOCUSR (local users: industries + households), etc.
        model.add_sets(
            [
                Set(name="COM", elements=cal.sets["COM"], description="commodities"),
                Set(name="IND", elements=cal.sets["IND"], description="industries"),
                Set(name="FAC", elements=cal.sets["FAC"], description="factors"),
                Set(
                    name="LOCFIN",
                    elements=cal.sets["LOCFIN"],
                    description="households: Hou, Gov, Inv",
                ),
                Set(
                    name="LOCUSR",
                    elements=cal.sets["LOCUSR"],
                    description="industries + households",
                ),
                Set(
                    name="SRC",
                    elements=("dom", "imp"),
                    description="sources: domestic, import",
                ),
                Set(
                    name="CS",
                    elements=cal.sets["CS"],
                    description="commodity-source pairs c.s",
                ),
                Set(
                    name="NODE", elements=cal.sets["NODE"], description="CES tree nodes"
                ),
            ]
        )

        kw: dict[str, Any] = {"values": cal.values, "start": cal.base}

        # Blocks in order:
        # 1. CESTree: the production and demand tree (all composite prices and quantities)
        # 2. SourcePrices: how dom and imp prices relate to tree prices
        # 3. ExportDemand: export demand (a function of dom price)
        # 4. GoodsMarkets: goods market clearing (demand = supply)
        # 5. FactorMarkets: factor demand and use (XT(f,i) for each factor)
        # 6. Absorption: final users' budgets (Cobb-Douglas)
        # 7. NationalAccounts: GDP income and expenditure, trade balance
        # 8. AgentPrices: price links (factor prices link to absorption numeraire)
        # 9. NumeraireExchangeRate: set the exchange rate numeraire to 1
        blocks = (
            CESTree(
                name="CESTree",
                quantity="XT",
                price="PT",
                shifter="LAM",
                node_set="NODE",
                owner_set="LOCUSR",
                alpha="alpha_t",
                sigma="sigma_t",
                leaf_set="CS",
                leaf_quantity="X",
                leaf_alpha="alpha_cs",
                leaf_price="P",
                leaf_coef="one_cs",
                **kw,
            ),
            SourcePrices(**kw),
            ExportDemand(**kw),
            GoodsMarkets(**kw),
            FactorMarkets(**kw),
            Absorption(**kw),
            NationalAccounts(**kw),
            AgentPrices(
                name="AgentPrices",
                good_set="CS",
                agent_set="LOCUSR",
                agent_price="PA",
                rate="RATE",
                price="P",
                cells="pa_cells",
                **kw,
            ),
            NumeraireExchangeRate(**kw),
        )
        for block in _overwritten(blocks, overwrite):
            model.add_block(block)
        return model

    def period_model(self, overwrite: Sequence[Block] = ()) -> pyo.ConcreteModel:
        """The single-period Pyomo model at the calibrated base, all instruments
        (the exogenous variables the closure fixes) are fixed."""
        backend = PyomoBackend()
        backend.build(self.create_model(overwrite=overwrite))
        pm = backend.pyomo_model
        assert pm is not None  # PyomoBackend.build populates pyomo_model
        for instr in INSTRUMENTS:
            comp = pm.find_component(instr)
            if comp is not None:
                cast("Any", comp).fix()
        return pm

    def build(
        self, periods: Sequence[str], overwrite: Sequence[Block] = ()
    ) -> PeriodModel:
        """A fresh model with ``periods``: Pyomo's (``ModelTemplate.build``) or,
        on the family backend, the blocks' arrays, recorded anew on every call."""
        if self.backend != "family":
            return super().build(periods, overwrite)
        from equilibria.family.generic_arrays import build_arrays
        from equilibria.family.generic_periods import GenericFamilyPeriodModel

        t = tuple(periods)
        mp, backend, state = build_arrays(
            self.create_model(overwrite=overwrite), INSTRUMENTS, t
        )
        return GenericFamilyPeriodModel(mp, backend, state, t)

    def default_recipe(self) -> Recipe:
        """The default recipe: base (calibrate), check (replicate), shock."""
        if self.backend == "family":
            from equilibria.solver.newton_family import newton_family

            return simple_static(solver=newton_family())
        return simple_static()
