"""Purdue's GTAP 6.2 (GEMPACK TABLO ``gtap.tab``) as a levels template.

The levels counterpart of the TABLO's 210 linearised equations: five
``CESTree`` nests, the shared ``CDEDemand`` and the model-specific blocks of
``blocks.py``, solved as a square system with a zero objective on Pyomo
(IPOPT). Base: the calibrated point, every market price 1. Check: an unshocked
replication, solved from the base (it absorbs the HAR's float32 noise). Shock:
the run's shock walked in K step periods (default K = 4, design Decision 1),
each with the three Divisia rows written from the previous period; with
``divisia="fisher"`` one step with Fisher rows instead (a reported variant).

Closures: ``std`` (init.cmf) and ``unemp`` (std with the real wage of
UnSkLab in EU_28 fixed and its employment free), read with the shock from a
GEMSIM ``run.cmf``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
import pyomo.environ as pyo
from pydantic import Field, field_validator

from equilibria.backends.pyomo_backend import PyomoBackend
from equilibria.blocks.base import Block
from equilibria.blocks.demand.cde import CDEDemand
from equilibria.blocks.production import CESTree
from equilibria.core import Set
from equilibria.core.recipe import Recipe
from equilibria.model import Model
from equilibria.templates.base import ModelTemplate
from equilibria.templates.gtap6.blocks import (
    CARRY,
    FLOOR,
    BilateralPrices,
    Divisia,
    DivisiaRows,
    FirmLinks,
    GlobalBank,
    GoodsMarkets,
    LeafTree,
    RegionalHousehold,
    Shifters,
    TaxWedges,
    TradeMargins,
    carry_values,
)
from equilibria.templates.gtap6.calibration import GOV, IMP, OUT, TOT, calibrate, pair
from equilibria.templates.gtap6.closure import Gtap6ClosureConfig
from equilibria.templates.gtap6.cmf import Closure, expected_cells
from equilibria.templates.gtap6.data import Gtap6Data, load_gtap6

# GEMPACK exogenous variable -> levels variable (same index, but ``ams``)
EXOGENOUS_LEVELS: dict[str, str] = {
    v: v.upper()
    for v in [
        "afall",
        "afcom",
        "afeall",
        "afecom",
        "afereg",
        "afesec",
        "afreg",
        "afsec",
        "aoall",
        "aoreg",
        "aosec",
        "atd",
        "atf",
        "atm",
        "ats",
        "au",
        "avareg",
        "avasec",
        "cgdslack",
        "dpgov",
        "dppriv",
        "dpsave",
        "endwslack",
        "incomeslack",
        "pfactwld",
        "pop",
        "profitslack",
        "psaveslack",
        "qo",
        "tm",
        "tms",
        "to",
        "tp",
        "tradslack",
        "tx",
        "txs",
        "pfactreal",
    ]
}


def levels_cell(var: str, index: tuple[str, ...]) -> tuple[str, tuple[str, ...]]:
    """The levels cell of an exogenous TABLO cell."""
    if var == "ams":
        i, r, s = index
        return "AMS", (r, IMP, pair(i, s))
    if var not in EXOGENOUS_LEVELS:
        raise ValueError(f"exogenous {var}: no levels variable")
    return EXOGENOUS_LEVELS[var], index


def count_free_and_rows(pm: Any) -> tuple[int, int]:
    free = sum(1 for v in pm.component_data_objects(pyo.Var) if not v.fixed)
    rows = sum(1 for _ in pm.component_data_objects(pyo.Constraint, active=True))
    return free, rows


def _fix(pm: Any, name: str, index: tuple, value: float | None = None) -> None:
    comp = pm.find_component(name)
    cell = comp[index] if index else comp
    cell.fix(value) if value is not None else cell.fix()


def _drop(pm: Any, row: str, index: tuple) -> None:
    comp = pm.find_component(f"{row}_con")
    if index in comp:
        comp[index].deactivate()


# a zero-data cell to fix: (variable, index, value; None = at its start)
ZeroFix = tuple[str, tuple, float | None]


def fix_zero_data_cells(pm: Any, cal: Any) -> dict[str, int]:
    """Fix the cells zero data leaves without economics on the Pyomo model
    ``pm`` and drop their rows (``zero_data_cells``). Returns the count per
    variable."""
    fixes, drops = zero_data_cells(cal)
    out: dict[str, int] = {}
    for name, index, value in fixes:
        _fix(pm, name, index, value)
        out[name] = out.get(name, 0) + 1
    for row, index in drops:
        _drop(pm, row, index)
    return out


def zero_data_cells(cal: Any) -> tuple[list[ZeroFix], list[tuple[str, tuple]]]:
    """The cells zero data leaves without economics, to fix, and the rows to
    drop (design, "Zero data": GTAP 6.2 has no ID01, its zero cells are dead
    flows), in the order they are fixed. A row is ``(family, index)``; the
    family is the equation name, without Pyomo's ``_con``.

    - a tree child with no edge (zero share) is fixed at 0; a tree parent with
      no child (no row of its own) at its start, unless another block prices
      it (the firm tree's endowment nodes: ``TaxWedges``);
    - the CET leaves ``QOES`` with no edge are fixed at 0 and their link row
      ``e_qoes`` dropped; their ``PMES`` (no CET row) at 1;
    - ``QTMFSD`` with ``tau = 0`` and ``QST`` with ``theta = 0``: 0, rows
      dropped;
    - an import composite with no source: ``QIMT`` 0 and ``PIMT`` 1, its
      market row dropped."""
    v, sets = cal.values, cal.sets
    fixes: list[ZeroFix] = []
    drops: list[tuple[str, tuple]] = []

    def fix(name: str, index: tuple, value: float | None = None) -> None:
        fixes.append((name, index, value))

    def tree(q: str, p: str, nodes: str, owners: str, alpha: Any, leaf_alpha: Any,
             leaves: str, lq: str, tops: frozenset[str], first: bool = False,
             priced: frozenset[str] = frozenset()) -> None:  # fmt: skip
        """``tops``: the nodes that are no child by design (another block's
        row pins their quantity); ``priced``: parents another block prices."""
        a = np.moveaxis(alpha, 0, -1) if first else alpha
        la = np.moveaxis(leaf_alpha, 0, -1) if first else leaf_alpha
        is_child = a.any(axis=1)  # (node, owner)
        has_kid = a.any(axis=0) | la.any(axis=0)  # (parent, owner)
        for k, n in enumerate(sets[nodes]):
            for j, o in enumerate(sets[owners]):
                key = (o, n) if first else (n, o)
                if n not in tops and not is_child[k, j]:
                    fix(q, key, 0.0)
                if not has_kid[k, j] and n not in priced:
                    fix(p, key)
        leaf_edge = la.any(axis=1)  # (leaf, owner)
        for k, g in enumerate(sets[leaves]):
            for j, o in enumerate(sets[owners]):
                if not leaf_edge[k, j]:
                    fix(lq, (g, o), 0.0)

    endw = frozenset(sets["ENDW"])
    tree("QFT", "PFT", "FNODE", "FOWN", v["alpha_f"], v["leaf_f"], "HLEAF", "QFS",
         tops=frozenset({OUT}), priced=endw)  # fmt: skip
    tree("QPT", "PPT", "TRAD", "REG", v["alpha_h"], v["leaf_h"], "HLEAF", "QPS",
         tops=frozenset(sets["TRAD"]), first=True)  # fmt: skip
    tree("QGT", "PGT", "GNODE", "REG", v["alpha_g"], v["leaf_g"], "HLEAF", "QGS",
         tops=frozenset({GOV}))  # fmt: skip
    tree("QIMT", "PIMT", "INODE", "IMPO", v["alpha_m"], v["leaf_m"], "REG", "QXS",
         tops=frozenset({IMP}))  # fmt: skip
    tree("QET", "PET", "CNODE", "EOWN", v["alpha_c"], v["leaf_c"], "PROD", "QOES",
         tops=frozenset({TOT}))  # fmt: skip
    # the CET leaves with no edge: QOES = QFT(e) is 0 = 0, PMES has no row
    for (j, o), a in zip(
        [(j, o) for j in sets["PROD"] for o in sets["EOWN"]],
        v["leaf_c"][:, 0, :].reshape(-1),
        strict=True,
    ):
        if a == 0:
            drops.append(("e_qoes", (j, o)))
            fix("PMES", (j, o), 1.0)
    # an import composite with no source
    for k, o in enumerate(sets["IMPO"]):
        if not v["leaf_m"][:, 0, k].any():
            fix("QIMT", (IMP, o), 0.0)
            i, r = o.rsplit(".", 1)
            drops.append(("e_qim", (i, r)))
    tau = v["tau"]
    for idx in zip(*np.nonzero(tau == 0), strict=True):
        key = tuple(sets[s][k] for s, k in zip(("MARG", "TRAD", "REG", "REG"), idx,
                                               strict=True))  # fmt: skip
        fix("QTMFSD", key, 0.0)
        drops.append(("e_qtmfsd", key))
    for idx in zip(*np.nonzero(v["theta_t"] == 0), strict=True):
        key = (sets["MARG"][idx[0]], sets["REG"][idx[1]])
        fix("QST", key, 0.0)
        drops.append(("e_qst", key))
    return fixes, drops


def _check_live(cal: Any) -> None:
    """Dead sectors, households or import-free goods are not written (none
    in the three datasets): raise rather than build a singular system."""
    raw = cal.raw
    if (raw["vom_p"] <= 0).any() or (raw["vpa"] <= 0).any():
        raise NotImplementedError(
            f"{cal.data.dataset}: a sector with no output or a good with no "
            "private demand; the template does not write those cells"
        )


class Gtap6(ModelTemplate):
    """Purdue's GTAP 6.2 as a levels blocks template (``gtap6_3x3``,
    ``gtap6_10x7``, ``gtap6_20x41``; closures ``std`` and ``unemp``)."""

    name: str = Field(default="Gtap6")
    description: str = Field(default="Purdue GTAP 6.2 (TABLO blocks, levels)")
    dataset: str | Path | Gtap6Data = Field(
        default="gtap6_3x3",
        description="a bundled base, a data/ dataset or a folder (load_gtap6); "
        "a loaded Gtap6Data is taken by its folder",
    )
    closure: Closure | Gtap6ClosureConfig = Field(
        default="std", description="std or unemp, by name or as a Gtap6ClosureConfig"
    )
    divisia: Divisia = Field(
        default="tornqvist",
        description="tornqvist: Divisia rows chained over the step periods "
        "(the default, in parity); fisher: one end-point step with Fisher rows "
        "(a reported variant)",
    )
    backend: Literal["pyomo", "family"] = Field(
        default="pyomo",
        description="pyomo, or family (JAX: the arrays of the blocks, no Pyomo model)",
    )

    @field_validator("closure", mode="before")
    @classmethod
    def _closure_by_name(cls, value: Any) -> Any:
        return value.closure if isinstance(value, Gtap6ClosureConfig) else value

    @field_validator("dataset", mode="before")
    @classmethod
    def _data_by_folder(cls, value: Any) -> Any:
        if isinstance(value, Gtap6Data):
            if value.folder is None:
                raise ValueError(
                    "gtap6: a Gtap6Data built by hand has no folder to read; "
                    "write the base to a folder and pass that folder"
                )
            source = value.folder
            if value is not load_gtap6(source):
                raise ValueError(
                    "gtap6: this Gtap6Data was edited after load(); the template "
                    "reads its base from the folder, so write the edited base to a "
                    "folder and pass that folder"
                )
            return source
        return value

    @property
    def closure_name(self) -> Closure:
        """``std`` or ``unemp`` (the validator stores a config by its name)."""
        assert not isinstance(self.closure, Gtap6ClosureConfig)
        return self.closure

    def data(self) -> Gtap6Data:
        """The base of ``dataset`` (``load_gtap6``)."""
        assert not isinstance(self.dataset, Gtap6Data)  # the validator took its folder
        return load_gtap6(self.dataset)

    def calibration(self) -> Any:
        return calibrate(self.data())

    def create_model(
        self, calibration: Any = None, overwrite: Sequence[Block] = ()
    ) -> Model:
        cal = calibration or self.calibration()
        _check_live(cal)
        model = Model(name=self.name, description=self.description)
        model.add_sets([Set(name=k, elements=v) for k, v in cal.sets.items()])
        start = dict(cal.base)
        b, z = cal.values["cde_b"], cal.values["cde_alpha"]
        start["CDET"] = b * z / np.asarray(cal.raw["privexp"])[:, None] ** b
        start["CDES"] = start["CDET"].sum(axis=1)
        start.update(_carry_start(cal))
        kw: dict[str, Any] = {"values": cal.values, "start": start, "lower": FLOOR}
        own: dict[str, Any] = {"values": cal.values, "start": start}
        trees = (
            CESTree(name="FirmTree", quantity="QFT", price="PFT", shifter="LAMF",
                    node_set="FNODE", owner_set="FOWN", alpha="alpha_f",
                    sigma="sigma_f", leaf_set="HLEAF", leaf_alpha="leaf_f",
                    leaf_quantity="QFS", leaf_price="PFS", leaf_coef="one_hleaf",
                    prefix="f", **kw),
            LeafTree(name="HouseholdTree", quantity="QPT", price="PPT",
                    node_set="TRAD", owner_set="REG", alpha="alpha_h",
                    sigma="sigma_h", leaf_set="HLEAF", leaf_alpha="leaf_h",
                    leaf_quantity="QPS", leaf_price="PPS", leaf_coef="one_hleaf",
                    owner_first=True, prefix="h", **kw),
            CESTree(name="GovTree", quantity="QGT", price="PGT", node_set="GNODE",
                    owner_set="REG", alpha="alpha_g", sigma="sigma_g",
                    leaf_set="HLEAF", leaf_alpha="leaf_g", leaf_quantity="QGS",
                    leaf_price="PGS", leaf_coef="one_hleaf", prefix="g", **kw),
            LeafTree(name="ImportTree", quantity="QIMT", price="PIMT",
                    node_set="INODE", owner_set="IMPO", alpha="alpha_m",
                    sigma="sigma_m", leaf_set="REG", leaf_alpha="leaf_m",
                    leaf_quantity="QXS", leaf_price="PMS", leaf_coef="one_reg",
                    leaf_shifter="AMS", prefix="m", **kw),
            LeafTree(name="SluggishTree", quantity="QET", price="PET",
                    node_set="CNODE", owner_set="EOWN", alpha="alpha_c",
                    sigma="sigma_c", leaf_set="PROD", leaf_alpha="leaf_c",
                    leaf_quantity="QOES", leaf_price="PMES", leaf_coef="one_prod",
                    prefix="c", **kw),
        )  # fmt: skip
        blocks: tuple[Block, ...] = (
            *trees,
            CDEDemand(name="CDEDemand", owner_set="REG", household_set="REG",
                      bundle_set="TRAD", cells="cde_cells", alpha="cde_alpha",
                      b="cde_b", e="cde_e", quantity="QPT", price="PPT",
                      income="YP", population="POP", term="CDET", scale="CDES",
                      utility="UP", money_metric="CDEMM", share="CONSHR", **kw),
            *(b(**own) for b in (Shifters, FirmLinks, TaxWedges, BilateralPrices,
                                 TradeMargins, GoodsMarkets, RegionalHousehold)),
            GlobalBank(rordelta=int(cal.raw["rordelta"]), **own),
            DivisiaRows(mode=self.divisia, **own),
        )  # fmt: skip
        by_name = {blk.name: blk for blk in overwrite}
        stray = sorted(set(by_name) - {blk.name for blk in blocks})
        if stray:
            raise ValueError(f"@overwrite block(s) {stray} match no block")
        for block in blocks:
            model.add_block(by_name.get(block.name, block))
        return model

    def period_model(self, overwrite: Sequence[Block] = ()) -> pyo.ConcreteModel:
        """The single-period model at the calibrated base: the closure's
        exogenous cells fixed (from the dataset's ``run.cmf`` files), the
        Divisia carry cells fixed, then the zero-data cells. Raises unless the
        free cells and the rows are as many."""
        cal = self.calibration()
        backend = PyomoBackend()
        backend.build(self.create_model(calibration=cal, overwrite=overwrite))
        pm = backend.pyomo_model
        assert pm is not None
        for var, index in expected_cells(self.closure_name, self.data()):
            name, key = levels_cell(var, index)
            _fix(pm, name, key)
        for name in CARRY:
            comp = cast("Any", pm.find_component(name))
            for k in comp:
                comp[k].fix()
        fix_zero_data_cells(pm, cal)
        free, rows = count_free_and_rows(pm)
        if free != rows:
            raise ValueError(
                f"{self.dataset} {self.closure_name}: {free} free, {rows} rows"
            )
        return pm

    def build(self, periods: Sequence[str], overwrite: Sequence[Block] = ()) -> Any:
        """A fresh model with ``periods``: Pyomo's (``ModelTemplate.build``) or,
        on the family backend, the blocks' arrays recorded anew on every call
        with the single-period model's fixed cells and dropped rows
        (``family.build_family``)."""
        if self.backend != "family":
            return super().build(periods, overwrite)
        from equilibria.templates.gtap6.family import build_family

        cal = self.calibration()
        model = self.create_model(calibration=cal, overwrite=overwrite)
        closure = [
            (*levels_cell(var, index), None)
            for var, index in sorted(expected_cells(self.closure_name, self.data()))
        ]
        fixes, drops = zero_data_cells(cal)
        return build_family(model, tuple(periods), closure, CARRY, fixes, drops)

    def default_recipe(self) -> Recipe:
        from equilibria.templates.gtap6.recipe import (
            gtap6_path,
            newton_family_relative,
            newton_relative,
        )

        family = self.backend == "family"
        solver = newton_family_relative() if family else newton_relative()
        return gtap6_path(steps=1 if self.divisia == "fisher" else 4, solver=solver)


def _carry_start(cal: Any) -> dict[str, Any]:
    """The carry cells at the base: the base's own levels and weights."""
    sets, base = cal.sets, cal.base
    idx = {
        "PM": (sets["NSAV"], sets["REG"]), "QO": (sets["NSAV"], sets["REG"]),
        "PPT": (sets["REG"], sets["TRAD"]), "CONSHR": (sets["REG"], sets["TRAD"]),
    }  # fmt: skip

    def get(name: str, index: tuple) -> float:
        arr = np.asarray(base[name], dtype=float)
        if not index:
            return float(arr)
        if name in idx:
            a, b = idx[name]
            return float(arr[a.index(index[0]), b.index(index[1])])
        return float(arr[sets["REG"].index(index[0])])

    vals = carry_values(get, sets["REG"], sets["TRAD"], sets["ENDW"],
                        cal.values["delta"])  # fmt: skip
    out: dict[str, Any] = {}
    for name, cells in vals.items():
        if name in ("PME0", "WE0"):
            out[name] = np.array([[cells[(e, r)] for r in sets["REG"]]
                                  for e in sets["ENDW"]])  # fmt: skip
        elif name in ("PP0", "SH0"):
            out[name] = np.array([[cells[(r, i)] for i in sets["TRAD"]]
                                  for r in sets["REG"]])  # fmt: skip
        elif name == "PFW0":
            out[name] = cells[()]
        else:
            out[name] = np.array([cells[(r,)] for r in sets["REG"]])
    return out


def levels_shock(shocks: Mapping[str, Mapping[tuple[str, ...], float]]) -> dict:
    """A cmf's shocks (``{GEMPACK var: {cell: pct}}``) as levels cells."""
    out: dict[str, dict[tuple, float]] = {}
    for var, cells in shocks.items():
        for index, pct in cells.items():
            name, key = levels_cell(var, index)
            out.setdefault(name, {})[key] = pct
    return out


def run_exercise(
    dataset: str,
    experiment: str,
    steps: int = 4,
    divisia: Divisia = "tornqvist",
    solver: Any = None,
    backend: Literal["pyomo", "family"] = "pyomo",
) -> Any:
    """The recorded run ``experiment`` of ``dataset`` (closure and shock from
    its ``run.cmf``), the shock walked in ``steps`` periods, on ``backend``
    (its default solver unless ``solver`` is given). Returns the ``Exercise``
    after ``run()``."""
    from equilibria.core.exercise import Exercise
    from equilibria.templates.gtap6.cmf import load_run
    from equilibria.templates.gtap6.recipe import gtap6_path

    run = load_run(dataset, experiment)
    if divisia == "fisher" and steps != 1:
        raise ValueError("the Fisher variant is one end-point step (steps=1)")
    template = Gtap6(
        dataset=dataset, closure=run.closure, divisia=divisia, backend=backend
    )
    if solver is None and backend == "family":
        from equilibria.templates.gtap6.recipe import newton_family_relative

        solver = newton_family_relative()
    recipe = gtap6_path(steps=steps, solver=solver)
    ex = Exercise(template, recipe, shock=levels_shock(run.shocks))
    ex.run()
    return ex
