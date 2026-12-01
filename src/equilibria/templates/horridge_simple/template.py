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

from collections.abc import Mapping, Sequence
from typing import Any, Literal, cast

import numpy as np
import pyomo.environ as pyo
from pydantic import Field

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.production import CESTree
from equilibria.core import Set
from equilibria.core.period_model import PeriodModel
from equilibria.core.recipe import Recipe
from equilibria.model import Model
from equilibria.templates.base import ModelTemplate
from equilibria.templates.horridge_simple.blocks import (
    Absorption,
    AgentPrices,
    ExportDemand,
    FactorMarkets,
    GoodsMarkets,
    NationalAccounts,
    SourcePrices,
)
from equilibria.templates.horridge_simple.calibration import TOP, calibrate
from equilibria.templates.horridge_simple.cmf import closure_cells
from equilibria.templates.horridge_simple.data import load_simple
from equilibria.templates.horridge_simple.recipe import simple_static

# GEMPACK variable -> levels variable, for every variable a closure may fix;
# the index is the same (xfac(f,i) is the tree's XT(f,i): node f, owner i)
LEVELS: dict[str, str] = {
    "afac": "AFAC",
    "ffac": "FFAC",
    "fqexp": "FQEXP",
    "ftot": "FTOT",
    "pfimp": "PFIMP",
    "phi": "PHI",
    "xfac_i": "XFAC_I",
    "ffac_i": "FFAC_I",
    "xfac": "XT",
}
# the instruments a shock may change (family backend)
INSTRUMENTS: tuple[str, ...] = ("AFAC", "FFAC", "FQEXP", "FTOT", "PFIMP", "PHI")


def fix_zero_data_cells(pm: Any, cal: Any) -> int:
    """Fix the cells the TABLO's ID01 guards leave without economics, at their
    base level (design, "Zero data"). Returns how many.

    - ``X(c.s,u)`` with no leaf edge (``USE(c,s,u) = 0``): 0;
    - ``XT(node,u)``, ``node`` not the top and a child of no parent for ``u``
      (va and factors for final users, ``FACTOR = 0``, ``USE_S = 0``): 0;
    - ``PT(node,u)``, ``node`` a parent of nothing for ``u`` and not a factor
      price of an industry (``e_pfac``): 1;
    - ``LAM(node,u)`` other than the factor-using shifters ``(f,i)`` that
      ``e_lam`` ties to ``AFAC``: 1 (the tree's other shifters are not
      SIMPLE's);
    - ``XDEM(c.s)`` with ``SALES(c,s) = 0`` and ``XEXP(c)`` with no exports:
      0, and their rows ``e_xdem`` and ``e_xexp`` dropped."""
    v, sets = cal.values, cal.sets
    nodes, users, cs = sets["NODE"], sets["LOCUSR"], sets["CS"]
    facs, inds = set(sets["FAC"]), set(sets["IND"])
    is_child = np.asarray(v["alpha_t"]).any(axis=1)  # (node, owner)
    has_child = np.asarray(v["alpha_t"]).any(axis=0) | np.asarray(v["alpha_cs"]).any(
        axis=0
    )  # (node, owner)
    leaf_edge = np.asarray(v["alpha_cs"]).any(axis=1)  # (leaf, owner)
    cells: list[tuple[str, tuple[str, str]]] = []
    for k, node in enumerate(nodes):
        for j, u in enumerate(users):
            factor_cell = node in facs and u in inds
            if node != TOP and not is_child[k, j]:
                cells.append(("XT", (node, u)))
            if not has_child[k, j] and not factor_cell:
                cells.append(("PT", (node, u)))
            if not factor_cell:
                cells.append(("LAM", (node, u)))
    for k, g in enumerate(cs):
        for j, u in enumerate(users):
            if not leaf_edge[k, j]:
                cells.append(("X", (g, u)))
    for name, index in cells:
        pm.find_component(name)[index].fix()
    # a market with no data: E_xdem's ID01[SALES] and no export base, the cell
    # is 0 and its row goes (left in, it pins a free 0 at its bound)
    rows: list[tuple[str, str, tuple[str]]] = []
    rows += [
        ("XDEM", "e_xdem", (g,))
        for g, s in zip(cs, cal.base["XDEM"], strict=True)
        if s == 0
    ]
    coms = sets["COM"]
    rows += [
        ("XEXP", "e_xexp", (c,))
        for c, e in zip(coms, v["xexp0"], strict=True)
        if e == 0
    ]
    for name, row, index in rows:
        pm.find_component(name)[index].fix(0.0)
        pm.find_component(f"{row}_con")[index].deactivate()
    return len(cells) + len(rows)


def count_free_and_rows(pm: Any) -> tuple[int, int]:
    free = sum(1 for v in pm.component_data_objects(pyo.Var) if not v.fixed)
    rows = sum(1 for _ in pm.component_data_objects(pyo.Constraint, active=True))
    return free, rows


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
    closure: Literal["fixcap", "mobcap"] = Field(
        default="fixcap",
        description="fixcap (industry capital fixed) or mobcap (capital mobile)",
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
        # 1. CESTree: the production and demand tree (all composite prices and quantities
        #    including leaf prices PA for each (CS, LOCUSR))
        # 2. AgentPrices: PA(c,s,u) = P(c,s), no agent-specific markups
        # 3. SourcePrices: how dom and imp prices relate to tree prices
        # 4. ExportDemand: export demand (a function of dom price)
        # 5. GoodsMarkets: goods market clearing (demand = supply)
        # 6. FactorMarkets: factor demand and use (XT(f,i) for each factor)
        # 7. Absorption: final users' budgets (Cobb-Douglas)
        # 8. NationalAccounts: GDP income and expenditure, trade balance
        # PHI (the numeraire) is fixed by the closure: phi is exogenous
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
                leaf_price="PA",
                leaf_coef="one_cs",
                **kw,
            ),
            AgentPrices(**kw),
            SourcePrices(**kw),
            ExportDemand(**kw),
            GoodsMarkets(**kw),
            FactorMarkets(**kw),
            Absorption(**kw),
            NationalAccounts(**kw),
        )
        for block in _overwritten(blocks, overwrite):
            model.add_block(block)
        return model

    def period_model(self, overwrite: Sequence[Block] = ()) -> pyo.ConcreteModel:
        """The single-period Pyomo model at the calibrated base: the closure's
        exogenous cells fixed (read from the dataset's ``run.cmf`` files of
        ``closure``, through ``LEVELS``), then every cell that no row reads
        (the ID01 guards: zero data, nodes an owner does not have) fixed at its
        base. Raises unless the free cells and the rows are as many."""
        cal = self.calibration()
        backend = PyomoBackend()
        backend.build(self.create_model(calibration=cal, overwrite=overwrite))
        pm = backend.pyomo_model
        assert pm is not None  # PyomoBackend.build populates pyomo_model
        for var, index in closure_cells(self.dataset, self.closure):
            if var not in LEVELS:
                raise ValueError(f"exogenous {var}: no levels variable in LEVELS")
            comp = cast("Any", pm.find_component(LEVELS[var]))
            (comp[index] if index else comp).fix()
        fix_zero_data_cells(pm, cal)
        pm.find_component("XGDP").fix()  # computed after the solve, no row
        free, rows = count_free_and_rows(pm)
        if free != rows:
            raise ValueError(f"{self.dataset} {self.closure}: {free} free, {rows} rows")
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


def levels_shock(shocks: Mapping[str, Mapping[tuple[str, ...], float]]) -> dict:
    """A cmf's shocks (``{GEMPACK var: {cell: pct}}``) as ``apply_shock`` takes
    them: the levels instrument of each variable (``LEVELS``), same cells."""
    out: dict[str, dict[tuple[str, ...], float]] = {}
    for var, cells in shocks.items():
        if var not in LEVELS:
            raise ValueError(f"shock on {var}: no levels variable in LEVELS")
        out[LEVELS[var]] = dict(cells)
    return out


def run_exercise(dataset: str, experiment: str, solver: Any = None) -> Any:
    """The recorded run ``experiment`` of ``dataset``: its closure and shock
    from its ``run.cmf``. Returns the ``Exercise`` after ``run()``."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.horridge_simple.cmf import read_cmf, run_cmf
    from equilibria.templates.horridge_simple.data import load_simple

    run = read_cmf(run_cmf(dataset, experiment), load_simple(dataset))
    template = HorridgeSimple(dataset=dataset, closure=run.closure)
    recipe = simple_static(solver) if solver is not None else None
    ex = Exercise(template, recipe, shock=levels_shock(run.shocks))
    ex.run()
    return ex
