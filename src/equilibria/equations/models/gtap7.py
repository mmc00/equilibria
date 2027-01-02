"""GTAP v7: the sample base its blocks are described on, and the check of each formula."""

from __future__ import annotations

import copy
import math
import tempfile
from collections.abc import Generator, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import cache, reduce
from itertools import combinations, product
from pathlib import Path
from types import FunctionType
from typing import Any

import numpy as np

from equilibria.babel.har import read_har
from equilibria.babel.har.writer import write_har
from equilibria.blocks.gtap import _derived_params as dp
from equilibria.blocks.gtap.closure import ClosureBlock
from equilibria.blocks.gtap.demand_utility import DemandUtilityBlock
from equilibria.blocks.gtap.factor import FactorBlock
from equilibria.blocks.gtap.production_supply import ProductionSupplyBlock
from equilibria.blocks.gtap.trade_armington_bilateral import ArmingtonBilateralBlock
from equilibria.blocks.gtap.trade_cet import TradeCETBlock
from equilibria.equations.fold import generalize
from equilibria.equations.models.levels import gap, random_levels
from equilibria.equations.named import (
    DescribingModel,
    Named,
    NamedDict,
    named_floats,
    named_intrinsics,
)
from equilibria.equations.names import Translation
from equilibria.equations.names import originals as names_of_originals
from equilibria.equations.tree import (
    Const,
    EquationError,
    Formula,
    Op,
    Ref,
    Sum,
    Tree,
    evaluate,
    refs,
)
from equilibria.family.recorder import Node, Residual, intrinsic
from equilibria.gtap import ClosureConfig, load
from equilibria.gtap._load import _folder
from equilibria.templates.gtap.gtap_block_model import (
    _IFSUB_REPORT_EQS,
    compose_block_sp,
)

TITLE = "GTAP v7"
BLOCKS: dict[str, type] = {
    "production": ProductionSupplyBlock,
    "supply": TradeCETBlock,
    "factors": FactorBlock,
    "demand": DemandUtilityBlock,
    "trade": ArmingtonBilateralBlock,
    "closure": ClosureBlock,
}
# The equations that can be asked for alone, and the block that writes each one.
EQUATIONS: dict[str, type] = {
    **dict.fromkeys(
        ("eq_nd", "eq_va", "eq_pxeq", "eq_pndeq", "eq_pvaeq",
         "eq_x", "eq_po", "eq_pp_rai", "eq_peq", "eq_xs"),
        ProductionSupplyBlock,
    ),
    **dict.fromkeys(("eq_xds", "eq_xet", "eq_xseq"), TradeCETBlock),
    **dict.fromkeys(
        ("eq_xft", "eq_xfeq", "eq_xfteq", "eq_pfeq",
         "eq_pfteq", "eq_pfaeq", "eq_pfyeq", "eq_kstock"),
        FactorBlock,
    ),
    **dict.fromkeys(
        ("eq_mfr_bs", "eq_mfr_sb", "eq_mfr_ss", "eq_pfact", "eq_mfw_bs",
         "eq_mfw_sb", "eq_mfw_ss", "eq_pwfact", "eq_pnum", "eq_walras"),
        ClosureBlock,
    ),
    **dict.fromkeys(
        ("eq_xc", "eq_xg", "eq_xi", "eq_xiagg", "eq_zcons", "eq_xcshr", "eq_phip",
         "eq_phi", "eq_pcons", "eq_pi", "eq_uh", "eq_pg", "eq_xg_agg", "eq_ug",
         "eq_psave", "eq_us", "eq_u", "eq_chisave", "eq_pigbl", "eq_xigbl", "eq_savf",
         "eq_chif", "eq_capAcct", "eq_kapEnd", "eq_arent", "eq_rorc", "eq_rore",
         "eq_rorg"),
        DemandUtilityBlock,
    ),
    **dict.fromkeys(
        ("eq_xaa_activity", "eq_xaa_hhd", "eq_xaa_gov", "eq_xaa_inv", "eq_xaa_tmg",
         "eq_dintxeq", "eq_mintxeq", "eq_xda", "eq_xma", "eq_xd_agg", "eq_xmt_agg",
         "eq_paa", "eq_xwmg", "eq_xmgm", "eq_pwmg", "eq_xtmg", "eq_ptmg", "eq_xweq",
         "eq_pmteq", "eq_pmeq", "eq_pmcifeq", "eq_pefobeq", "eq_peeq", "eq_peteq",
         "eq_pdeq"),
        ArmingtonBilateralBlock,
    ),
}  # fmt: skip

# The forms an equation can take, and when. The first is the one ``show`` prints.
CASES: dict[str, str] = {
    "ordinary": "",
    "zero": "elasticity equal to 0",
    "unit": "elasticity equal to 1",
    "infinite": "infinite elasticity",
    "shifters": "technology shifters in the data",
    "transformed": "finite elasticity between the domestic market and exports",
    "sluggish": "factor that moves between activities with a finite elasticity",
    "specific": "factor specific to an activity",
    "cobb_douglas": "Cobb-Douglas private demand (SUBPAR equal to 0)",
    "destinations": "finite elasticity between the destinations of exports",
    "no_margin": "good that no region sells as a transport margin",
}

# What the blocks read from dictionaries and not from the model.
_ELASTICITIES: dict[str, tuple[str, ...]] = {
    "sigmap": ("r", "a"),
    "sigmand": ("r", "a"),
    "sigmav": ("r", "a"),
    "omegas": ("r", "a"),
    "sigmas": ("r", "i"),
}
# (where it is, its name, its indices, the value of a cell the data does not have)
_DATA: list[tuple[str, str, tuple[str, ...], float]] = [
    *(("elasticities", n, d, math.nan) for n, d in _ELASTICITIES.items()),
    ("elasticities", "omegax", ("r", "i"), math.inf),
    ("elasticities", "omegaf", ("r", "f"), math.nan),
    ("elasticities", "etrae", ("r", "f"), math.inf),
    ("elasticities", "esubg", ("r",), 1.0),
    ("elasticities", "esubi", ("r",), 0.0),
    ("elasticities", "etaff", ("r", "f", "a"), 0.0),
    ("elasticities", "esubd", ("r", "i"), 2.0),
    ("elasticities", "esubm", ("r", "i"), 5.0),
    ("elasticities", "sigmam", ("i",), 1.0),
    ("elasticities", "omegaw", ("r", "i"), math.inf),
    ("shares.normalized", "import_source_share", ("r", "i", "rp"), 0.0),
    ("taxes", "rtxs", ("r", "i", "rp"), 0.0),
    ("shifts", "lambdand", ("r", "a"), 1.0),
    ("taxes", "kappaf_activity", ("r", "f", "a"), 0.0),
    ("benchmark", "vkb", ("r",), 0.0),
]

# What a block computes when it is set up and keeps in a dictionary of its own: the name of
# the dictionary there, the indices, and the name of each number it has.
_COMPUTED: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "arm_shares": (("r", "i", "aa"), ("alphad", "alpham")),
    "alphaa_tmg": (("r", "i"), ("alphaa_tmg",)),
}

# The equations that are only ``variable = 0`` where the data has no flow.
_ZERO_WITH_NO_FLOW = frozenset({"eq_xds", "eq_xet", "eq_xda", "eq_xma"})
# What is 0 in the base of every dataset under the closures of the model, or in some cells.
_ZERO_IN_THE_DATA = (
    "etaf", "fctts", "rsav",
    "dintx", "mintx", "dintx_tgt", "mintx_tgt", "imptx", "exptx",
)  # fmt: skip
_ONE_IN_THE_DATA = ("au", "axi")  # scales, not shares
_TINY = 1e-12  # what the blocks add to a divisor

# The nests of final demand, with the elasticity of each price index.
_FINAL = {"eq_pg": "esubg", "eq_pi": "esubi"}
# What closes the account of the residual region, which has no ``eq_savf`` under these.
_ONE_LEFT_OUT = ("capFix", "capShrFix", "capSFix")
# The CES nests of trade: the elasticity of each, and the indices it has in the equation.
_NESTS = {
    "eq_xda": ("esubd", ("r", "i")),
    "eq_xma": ("esubd", ("r", "i")),
    "eq_paa": ("esubd", ("r", "i")),
    "eq_pmteq": ("esubm", ("r", "i")),
    "eq_ptmg": ("sigmam", ("m",)),
}
# The price indices written relative to the price: both sides of GAMS's vanish with a large
# elasticity.
_DIVIDED = {"eq_paa": "pa", "eq_pmteq": "pmt"}
# The place of a weight among those of its nest, where the data can have one input only.
_PLACE = {"alphad": 1, "alpham": 2}
# The equations with one factor for each element of a set.
_PRODUCTS = frozenset({"eq_uh"})

# What ``unit_sigma="gams"`` does with an elasticity equal to 1.
_AT_ONE = {
    **dict.fromkeys(
        (
            "eq_nd",
            "eq_va",
            "eq_pxeq",
            "eq_pndeq",
            "eq_pvaeq",
            "eq_xfeq",
            "eq_xaa_activity",
            "eq_xg",
            "eq_xi",
            "eq_pg",
            "eq_pi",
            "eq_xaa_tmg",
            "eq_ptmg",
        ),
        "an elasticity equal to 1 is solved as 1.01",
    ),  # fmt: skip
    "eq_xs": "with an elasticity equal to 1 the equation is not written",
    "eq_pmteq": "with an elasticity equal to 1 the equation is not written",
    "eq_paa": "with an elasticity equal to 1 pa is the product of the two prices, each to "
    "the power of its share",
}

Values = dict[tuple[str, tuple[str, ...]], float]


def cases(closure: Any = None) -> list[str]:
    """The cases that exist under ``closure``: the exact Cobb-Douglas one needs
    ``unit_sigma="gempack"`` (under ``"gams"`` an elasticity of 1 is solved at 1.01)."""
    gams = _closure(closure).unit_sigma == "gams"
    return [c for c in CASES if not (gams and c == "unit")]


def notes(equation: str, forms: Sequence[Formula], closure: Any = None) -> list[str]:
    """What a reader needs beside the ``forms`` of ``equation``."""
    out = []
    closure = _closure(closure)
    if closure.if_sub and equation in _IFSUB_REPORT_EQS:
        out.append("substituted into the other equations")
    if closure.unit_sigma == "gams" and equation in _AT_ONE:
        out.append(_AT_ONE[equation])
    if equation in _ZERO_WITH_NO_FLOW:
        out.append("the quantity is 0 where the data has no flow")
    if equation == "eq_savf" and closure.savf_flag in _ONE_LEFT_OUT:
        out.append(
            "the residual region has no such equation: eq_capAcct closes its account"
        )
    if equation == "eq_u" and closure.savf_flag == "capFixDp":
        out.append("betas is its value at the start here, and a variable elsewhere")
    if equation == "eq_chisave":
        out.append(
            "this is the form of the base; after the base chiSave is a Tornqvist index "
            "of pi, with the mean of the weights of the base and of the period"
        )
    if equation in ("eq_xaa_tmg", "eq_xwmg", "eq_xmgm", "eq_pwmg"):
        out.append("only where the data has a transport margin")
    if equation in _DIVIDED and any(f.rhs == Const(1.0) for f in forms):
        out.append(
            f"the equation of GAMS, divided by the power of {_DIVIDED[equation]}"
        )
    if equation == "eq_pdeq":
        out.append("the sum skips an agent that buys no domestic good, whose xda is 0")
    if equation == "eq_pmteq":
        out.append("pmt is 1 for a good the region does not import")
    used = {r.name for f in forms for r in refs(f.lhs) + refs(f.rhs)}
    letters = {
        x.letter for f in forms for r in refs(f.lhs) + refs(f.rhs) for x in r.index
    }
    if "cap" in letters:
        out.append("cap is a capital factor")
    if "res" in letters:
        out.append("res is the residual region, the one whose account is left out")
    if "kappaf_activity" in used:
        out.append(
            "kappaf_activity is the rate in the data: a shock to kappaf is an error here"
        )
    if "rtxs" in used:
        out.append("rtxs is the rate in the data: a shock to exptx is an error here")
    if any(Const(_TINY) in _constants(f) for f in forms):
        out.append("10^-12 keeps a division from being by 0")
    if "c" in used:
        out.append(
            "w is the share parameter over the sum of the share parameters of the "
            "equation; c is the constant that makes the equation hold at the base prices"
        )
    return out


def _constants(formula: Formula) -> list[Const]:
    def of(tree: Tree) -> list[Const]:
        if isinstance(tree, Const):
            return [tree]
        if isinstance(tree, Op):
            return [c for a in tree.args for c in of(a)]
        return of(tree.body) if isinstance(tree, Sum) else []

    return of(formula.lhs) + of(formula.rhs)


def _no_lost_names(equation: str, formula: Formula) -> None:
    """An error if a parameter reached ``formula`` as a plain number: the formula would hold
    only in the data it was read on."""

    def look(tree: Tree) -> None:
        if isinstance(tree, Op):
            if tree.kind == "pow" and tree.args[1] == Const(0.0):
                raise EquationError(f"{equation}: an exponent of 0 has no name")
            for a in tree.args:
                look(a)
        elif isinstance(tree, Sum):
            look(tree.body)

    for c in _constants(formula):
        if c.value not in (0.0, 1.0, _TINY):
            raise EquationError(f"{equation}: {c.value:g} has no name")
    look(formula.lhs)
    look(formula.rhs)


def translation(names: str) -> Translation | None:
    """The names of the original, or None for the names of the code."""
    return None if names == "code" else Translation.load("gtap7", names)


def originals() -> dict[str, tuple[str, str]]:
    """What each equation says, and its name in the TABLO file and in GAMS."""
    return names_of_originals("gtap7")


@cache
def variables() -> frozenset[str]:
    """The names that are variables; the others are parameters."""
    model = _Block("production", sample(), _closure(None)).model
    return frozenset(model.variable_manager.list_vars())


def _closure(closure: Any) -> Any:
    if closure is None:
        return ClosureConfig.gtap_default()
    if not isinstance(closure, ClosureConfig):
        raise EquationError(f"closure={closure!r}: it has to be a ClosureConfig")
    return closure


# --- the sample base ---------------------------------------------------------------------


def _fill_the_zeros(base: dict[str, Any]) -> None:
    """Give a flow to the cells a sum would miss, without moving a row or column total.

    Each pair of activities exchanges a little of what they make, and an activity that does
    not use a factor (land, out of agriculture) takes a little of it for as much labor."""
    make, use = base["MAKB"].array, base["EVFB"].array
    moves: dict[str, list[tuple[int, int, int, float]]] = {"make": [], "use": []}
    regions, activities = range(make.shape[2]), range(make.shape[1])
    for r in regions:
        for one, two in combinations(activities, 2):
            part = 0.05 * float(min(make[one, one, r], make[two, two, r]))
            moves["make"] += [
                (one, one, r, -part),
                (two, two, r, -part),
                (one, two, r, part),
                (two, one, r, part),
            ]
        for factor, user in zip(*np.nonzero(use[:, :, r] <= 0), strict=True):
            owner, other = (
                int(np.argmax(x)) for x in (use[factor, :, r], use[:, user, r])
            )
            part = 0.01 * float(min(use[factor, owner, r], use[other, user, r]))
            moves["use"] += [
                (factor, owner, r, -part),
                (factor, user, r, part),
                (other, user, r, -part),
                (other, owner, r, part),
            ]
    for kind, headers in {
        "make": ("MAKB", "MAKS"),
        "use": ("EVFB", "EVFP", "EVOS"),
    }.items():
        for header in headers:
            array = np.array(base[header].array)
            for row, column, r, part in moves[kind]:
                array[row, column, r] += part
            base[header].array = array


def _fill_trade(params: Any, rng: np.random.Generator, case: str) -> None:
    """A flow, a margin and a tax on every route, and every good sold as a margin.

    In the data a region of one country does not trade with itself and only services are a
    margin, so a sum over the routes or the margins would miss a term."""
    bm, s, el = params.benchmark, params.sets, params.elasticities
    for r, i, rp in product(s.r, s.i, s.r):
        k = (r, i, rp)
        flow = max(bm.vxsb.get(k, 0.0), 0.05)
        margins = {m: flow * rng.uniform(0.01, 0.05) for m in s.i}
        params.taxes.rtxs[k] = rng.uniform(0.02, 0.1)
        bm.vxsb[k], bm.vfob[k] = flow, flow * (1 + params.taxes.rtxs[k])
        bm.vcif[k] = bm.vfob[k] + sum(margins.values())
        bm.vmsb[k] = bm.vcif[k] * (1 + rng.uniform(0.02, 0.1))
        bm.vtwr.update({(*k, m): x for m, x in margins.items()})
        params.shares.normalized.import_source_share[k] = rng.uniform(0.2, 0.8)
        params.shares.p_gw[k] = rng.uniform(0.2, 0.8)
    s.marg = ["none"] if case == "no_margin" else [*s.i]  # a name that no good has
    bm.vst = {(r, i): rng.uniform(0.05, 0.2) for r in s.r for i in s.i}
    unit, cells = case == "unit", [*product(s.r, s.i)]
    el.esubd = {k: 1.0 if unit else rng.uniform(1.5, 3.0) for k in cells}
    el.esubm = {k: 1.0 if unit else rng.uniform(2.0, 4.0) for k in cells}
    el.sigmam = {i: 1.0 if unit else rng.uniform(0.3, 0.9) for i in s.i}
    finite = case == "destinations"
    el.omegaw = {k: rng.uniform(1.0, 3.0) if finite else math.inf for k in cells}


@cache
def _sample(case: str) -> Any:
    source = _folder("nus333")
    sets, base, prm = (
        read_har(source / f) for f in ("sets.har", "basedata.har", "default.prm")
    )
    new = {str(a).strip(): "a" + str(a).strip() for a in sets["ACTS"].array}
    sets["ACTS"].array = np.array(list(new.values()), dtype=object)
    for headers in (base, prm):
        for h in headers.values():
            for n, name in enumerate(h.set_names or ()):
                if name == "ACTS":
                    h.set_elements[n] = [new[str(e).strip()] for e in h.set_elements[n]]
    _fill_the_zeros(base)
    unit, zero = case == "unit", case == "zero"
    for header, value in {
        "ESBT": 1.0 if unit else 0.0 if zero else 0.5,
        "ESBC": 1.0 if unit else 0.0 if zero else 0.4,
        "ESBV": 1.0 if unit else 0.0 if zero else 0.8,
        "ETRQ": -2.0,
        "ESBQ": 1.0 if unit else 0.0 if case == "infinite" else 0.25,
    }.items():
        prm[header].array = np.full_like(prm[header].array, value)
    with tempfile.TemporaryDirectory() as folder:
        for name, headers in {
            "sets.har": sets,
            "basedata.har": base,
            "default.prm": prm,
        }.items():
            write_har(Path(folder) / name, headers)
        params = load(folder)
    # another value in each cell, so that a wrong name or index gives another number
    rng, s, el = np.random.default_rng(1), params.sets, params.elasticities
    if not unit:
        for name in _ELASTICITIES:
            cells = getattr(el, name)
            setattr(el, name, {k: v * rng.uniform(0.6, 1.1) for k, v in cells.items()})
    tax = params.taxes.kappaf_activity  # a rate of 0 is not written in the formula
    el.esubg = dict.fromkeys(s.r, 1.0)
    el.esubi = dict.fromkeys(s.r, 1.0)
    if not unit:
        el.esubg = {r: rng.uniform(0.3, 0.9) for r in s.r}
        el.esubi = {r: rng.uniform(0.3, 0.9) for r in s.r}
    if case == "cobb_douglas":
        el.subpar = dict.fromkeys(el.subpar, 0.0)
    params.taxes.kappaf_activity = {
        (r, f, a): tax.get((r, f, a)) or 0.05 for r in s.r for f in s.f for a in s.a
    }
    _fill_trade(params, rng, case)
    s.cap = ["LABOR", "CAPITAL"]  # two, so that the sum over them is seen
    if case == "transformed":
        el.omegax = {(r, i): rng.uniform(1.0, 3.0) for r in s.r for i in s.i}
    if case in ("sluggish", "specific"):
        s.mf, s.sf = [], [*s.f] if case == "sluggish" else []
        el.etrae = {(r, f): -rng.uniform(0.5, 2.0) for r in s.r for f in s.f}
        el.etaff = {
            (r, f, a): rng.uniform(0.2, 0.9) for r in s.r for f in s.f for a in s.a
        }
    if case == "infinite":
        el.omegas = dict.fromkeys(el.omegas, math.inf)
    if case == "shifters":
        for name in ("axp", "lambdand", "lambdava"):
            cells = {(r, a): rng.uniform(0.8, 1.3) for r in s.r for a in s.a}
            setattr(params.shifts, name, cells)
        params.shifts.lambdaio = {
            (r, i, a): rng.uniform(0.8, 1.3) for r in s.r for i in s.i for a in s.a
        }
    return params


def sample(case: str = "ordinary") -> Any:
    """The base the formulas are read on: ``nus333`` with other names for the activities,
    where every activity makes every good and uses every factor, and with the elasticities
    of ``case``.

    So no label is in two sets and no sum misses a term, and a formula read in one cell is
    the formula of all of them."""
    if case not in CASES:
        raise EquationError(f"there is no case {case!r}; the cases are: {[*CASES]}")
    return copy.deepcopy(_sample(case))


# --- describing --------------------------------------------------------------------------


def _at(params: Any, where: str) -> Any:
    """``params.shares.normalized`` for ``"shares.normalized"``."""
    return reduce(getattr, where.split("."), params)


class _NamedCells(dict):
    """A dictionary a block computed, whose numbers have a name: one, or several (a tuple)."""

    def __init__(self, domains: tuple[str, ...], names: tuple[str, ...], data: Mapping):
        super().__init__(data)
        self.columns = [
            NamedDict(
                name, domains, {k: v[n] if isinstance(v, tuple) else v for k, v in data.items()}
            )
            for n, name in enumerate(names)
        ]  # fmt: skip

    def get(self, key: Any, default: Any = None) -> Any:
        if key not in self:
            return default
        cells = tuple(c[key] for c in self.columns)
        return cells if len(cells) > 1 else cells[0]


def _kept(rule: Any) -> Iterator[tuple[str, Any]]:
    """What a rule keeps from the setup of its block, with its name there, and what the
    functions it calls keep."""
    todo, seen = [rule], set()
    while todo:
        f = todo.pop()
        for name, cell in zip(f.__code__.co_freevars, f.__closure__ or (), strict=True):
            if id(cell) in seen:
                continue
            seen.add(id(cell))
            try:
                kept = cell.cell_contents
            except ValueError:  # not filled: a class that names itself
                continue
            yield name, cell
            if isinstance(kept, FunctionType):
                todo.append(kept)


class _Block:
    """One block composed on ``params``, with its names switched on. ``what`` is a block, or
    one equation of it."""

    def __init__(self, what: str, params: Any, closure: Any) -> None:
        params = copy.deepcopy(params)
        params.set_va_subsidy_basis(closure.va_subsidy_basis)
        params.set_unit_sigma(closure.unit_sigma)
        self.params, self.closure = params, closure
        self.unit_sigma = closure.unit_sigma
        self.residual = list(params.sets.r)[-1]
        self.model = compose_block_sp(params, params.sets, closure, self.residual)[0]
        owner = (BLOCKS | EQUATIONS)[what].__name__ + "."
        manager = self.model.equation_manager
        self.equations = {
            n: manager.get(n)
            for n in manager.list_equations()
            if type(manager.get(n)).__qualname__.startswith(owner)
            and (what in BLOCKS or n == what)
        }
        if not self.equations:
            raise EquationError(f"{what}: the closure does not have it")
        self.kept: dict[str, dict] = {}  # alphad, alpham, ...: what the setup computed
        for eq in self.equations.values():
            for name, cell in _kept(type(eq).build_expression):
                if name in _COMPUTED:
                    domains, names = _COMPUTED[name]
                    cells = _NamedCells(domains, names, cell.cell_contents)
                    self.kept |= {c.name: dict(c) for c in cells.columns}
        self.computed: Values = {}  # the weights and constants a helper gives

    def cells(self, name: str) -> list[dict[str, str]]:
        eq = self.equations[name]
        return [
            dict(zip(eq.domains, idx, strict=True))
            for idx in eq.get_indices(self.model.set_manager)
        ]

    @contextmanager
    def named(self) -> Generator[None]:
        """The dictionaries and helpers the rules read give named numbers."""
        places = [
            (_at(self.params, o), n, NamedDict(n, d, getattr(_at(self.params, o), n)))
            for o, n, d, _ in _DATA
        ]
        plain = [getattr(o, n) for o, n, _ in places]
        # a rule can hold the dictionary itself, taken when the block was set up
        held: dict[int, tuple[Any, Any, Any]] = {}
        for eq in self.equations.values():
            for name, cell in _kept(type(eq).build_expression):
                old = cell.cell_contents
                if name in _COMPUTED:
                    held[id(cell)] = (cell, old, _NamedCells(*_COMPUTED[name], old))
                for data, (_, _, new) in zip(plain, places, strict=True):
                    if old is data:
                        held[id(cell)] = (cell, data, new)
        coefficients = dp.cd_coefficients
        try:
            for o, n, new in places:
                setattr(o, n, new)
            for cell, _, new in held.values():
                cell.cell_contents = new
            dp.cd_coefficients = self._cd_coefficients(coefficients)
            with named_intrinsics(), named_floats():
                yield
        finally:
            dp.cd_coefficients = coefficients
            for cell, data, _ in held.values():
                cell.cell_contents = data
            for (o, n, _), data in zip(places, plain, strict=True):
                setattr(o, n, data)

    def letters(self, name: str) -> dict[str, str]:
        """The letters an equation has beside its own: ``res``, the residual region."""
        return {"res": self.residual} if name == "eq_walras" else {}

    def left_out(self, name: str, cell: Mapping[str, str]) -> bool:
        """Is it the residual region, whose account another equation closes?"""
        return name == "eq_savf" and cell["r"] == self.residual

    def half(self, name: str, cell: Mapping[str, str]) -> bool:
        """Is it the price of an agent that buys from one market only (the margins)?"""
        shares = (self.kept.get(n, {}).get((*cell.values(),)) for n in _PLACE)
        return name == "eq_paa" and 0.0 in shares

    def sets(self, model: DescribingModel) -> dict[str, list[str]]:
        """The sets of the model, and the capital factors (``cap``)."""
        names = self.model.set_manager.list_sets()
        return {n: getattr(model, n) for n in names} | {
            "cap": dp.capital_factors(self.params.sets)
        }

    def _cd_coefficients(self, original: Any) -> Any:
        """``cd_coefficients`` with names: ``w`` for each weight and ``c`` for the constant."""

        def named(alphas: Any, q0: Any, p0: float = 1.0) -> Any:
            weights, constant = original(
                [float(a) for a in alphas], [float(q) for q in q0], float(p0)
            )
            found = [refs(a.tree) for a in alphas]
            single = all(isinstance(a.tree, Ref) for a in alphas)
            single = single and len({r[0].name for r in found}) == 1
            out = []
            for n, (r, weight) in enumerate(zip(found, weights, strict=True), 1):
                place = _PLACE.get(r[0].name, n)
                ref = Ref("w" if single else f"w{place}", r[0].index)
                out.append(self._computed(ref, weight))
            common = tuple(
                i for i in found[0][0].index if all(i in r[0].index for r in found)
            )
            return out, self._computed(Ref("c", common), constant)

        return named

    def _computed(self, ref: Ref, value: float) -> Named:
        self.computed[ref.name, tuple(str(i.label) for i in ref.index)] = value
        return Named(ref, value)

    def describe(self, name: str, model: DescribingModel, cell: dict) -> Formula | None:
        try:
            row = self.equations[name].build_expression(model, tuple(cell.values()))
        except (TypeError, AttributeError) as e:
            raise EquationError(f"{name}: it cannot be described: {e}") from e
        if row is None or isinstance(row, Formula):
            return row
        raise EquationError(f"{name}: the block gave {row!r}, not an equation")


@cache
def _describe(what: str, case: str, closure_json: str) -> dict[str, Formula]:
    closure = ClosureConfig.model_validate_json(closure_json)
    b = _Block(what, sample(case), closure)
    model = DescribingModel.from_model(b.model)
    sets = b.sets(model)
    out: dict[str, Formula] = {}
    with b.named():
        for name in b.equations:
            # two letters with one label (a region and itself as a partner) do not say which
            cells = [c for c in b.cells(name) if len({*c.values()}) == len(c)]
            rows = [(c, b.describe(name, model, c)) for c in cells]
            if all(row is None for _, row in rows):
                continue  # the case does not have the equation
            whole = [
                (c, row) for c, row in rows if not (_no_flow(name, row) or b.half(name, c))
            ]  # fmt: skip
            rows = whole or rows
            forms = {}
            for cell, row in rows:
                if row is None and b.left_out(name, cell):
                    continue
                if row is None:
                    raise EquationError(f"{name}: no equation in {cell} of the sample")
                letters = cell | b.letters(name)
                products = name in _PRODUCTS
                form = generalize(row, letters, sets, products=products)
                forms.setdefault(form, cell)
            if len(forms) != 1:
                raise EquationError(
                    f"{name}: it has {len(forms)} forms in the {case} case, "
                    f"in {list(forms.values())}"
                )
            out[name] = next(iter(forms))
            _no_lost_names(name, out[name])
    return out


def describe(
    what: str, case: str = "ordinary", closure: Any = None
) -> dict[str, Formula]:
    """The formula of each equation of a block, in the order the block writes them, or of
    one equation."""
    return dict(_describe(what, case, _closure(closure).model_dump_json()))


# --- the check --------------------------------------------------------------------------


def check(
    what: str,
    params: Any,
    closure: Any = None,
    replace_formulas: Mapping[str, Formula] | None = None,
) -> dict[str, float]:
    """The largest gap, per equation, between the printed formula and the block's equation.

    Both residuals are taken in every cell of ``params`` that has the equation, with random
    variables (the benchmark times 0.5 to 1.5) and parameters (times 0.5 to 1), so an
    absent flow stays absent. The gap is relative to the larger side, or absolute if both are below 1. An
    equation with no cell is an error, not a gap of 0. ``replace_formulas`` puts another
    formula in the place of the printed one."""
    closure = _closure(closure)
    b = _Block(what, params, closure)
    forms = {c: describe(what, c, closure) for c in cases(closure)}
    recorded, model = random_levels(b.model, _ZERO_IN_THE_DATA, _ONE_IN_THE_DATA)
    sets = b.sets(model)
    gaps: dict[str, float] = {}
    for name in b.equations:
        rows = {}
        with named_intrinsics(intrinsic):
            for cell in b.cells(name):
                idx = tuple(cell.values())
                row = b.equations[name].build_expression(recorded, idx)
                if row is not None:
                    rows[idx] = (cell, _as_written(row))
        if not rows:
            raise EquationError(f"{name}: no cell of the data has it, nothing to check")
        absent: list[dict[str, str]] = []
        b.computed.clear()  # w and c are of one equation
        with b.named():
            for cell, _ in rows.values():  # fills b.computed too
                row = b.describe(name, model, cell)
                if _no_flow(name, row):
                    absent.append(cell)
        worst = 0.0
        for cell, truth in rows.values():
            if cell in absent:
                continue
            formula = (replace_formulas or {}).get(name) or _form_of_cell(
                name, forms, b, cell
            )
            try:
                left, right = (
                    evaluate(
                        side,
                        cell | b.letters(name),
                        lambda n, k: _look(b, model, n, k),
                        sets,
                    )
                    for side in (formula.lhs, formula.rhs)
                )
            except (ArithmeticError, ValueError):  # 0 to a negative power, log of 0
                worst = math.inf
                continue
            worst = max(worst, gap(left, right, truth))
        gaps[name] = worst
    return gaps


def _as_written(row: Residual) -> float:
    """Left minus right. The recorder, like Pyomo, turns ``ptmg[m] == pnum`` around: a
    variable with no index goes to the left."""
    scalar = [isinstance(x, Node) and x.op == "v" and x.args[3] for x in _sides(row)]
    alone = all(isinstance(x, Node) and x.op == "v" for x in _sides(row))
    return -row.evaluate() if alone and scalar == [True, False] else row.evaluate()


def _sides(row: Residual) -> tuple[Any, Any]:
    return row.lhs, row.rhs


def _no_flow(name: str, row: Formula | None) -> bool:
    """Is it the equation of a cell with no flow: a quantity of 0, or a price of 1?"""
    if row is None or not isinstance(row.lhs, Ref):
        return False
    return (name in _ZERO_WITH_NO_FLOW and row.rhs == Const(0.0)) or (
        name == "eq_pmteq" and row.rhs == Const(1.0)
    )


def _look(b: _Block, model: Any, name: str, labels: tuple[str, ...]) -> float:
    for where, known, _, missing in _DATA:
        if name == known:
            data = getattr(_at(b.params, where), name)
            number = float(data.get(labels, data.get(labels[0], missing)))
            if (
                name in (*_FINAL.values(), "sigmam")
                and number == 1.0
                and b.unit_sigma == "gams"
            ):
                return 1.01
            return number
    if name in b.kept:
        return float(b.kept[name].get(labels, 0.0))
    if name[0] in "cw" and name[1:] in ("", "1", "2") and not hasattr(model, name):
        return b.computed.get((name, labels), 0.0)  # an input the cell does not use
    view = getattr(model, name)
    return float(view[labels]) if labels else float(view)


def _form_of_cell(
    name: str,
    forms: Mapping[str, Mapping[str, Formula]],
    b: _Block,
    cell: Mapping[str, str],
) -> Formula:
    """The form the block writes in ``cell``, from the elasticities it depends on."""
    formula = forms["ordinary"][name]
    el = b.params.elasticities
    if name in ("eq_xds", "eq_xet", "eq_xseq"):
        finite = math.isfinite(el.omegax.get((cell["r"], cell["i"]), math.inf))
        return forms["transformed" if finite else "ordinary"][name]
    if name in _FINAL:
        sigma = getattr(el, _FINAL[name]).get(
            cell["r"], 1.0 if name == "eq_pg" else 0.0
        )
        return forms["unit" if sigma == 1.0 and "unit" in forms else "ordinary"][name]
    if name in _NESTS:
        elasticity, letters = _NESTS[name]
        sigma = _look(b, None, elasticity, tuple(cell[x] for x in letters))
        if name == "eq_ptmg" and not any(
            b.kept["alphaa_tmg"].get((r, cell["m"]), 0.0) > 0.0 for r in b.params.sets.r
        ):
            return forms["no_margin"][name]
        if name == "eq_paa" and sigma == 1.0 and b.unit_sigma == "gams":
            return describe(name, "unit", b.closure)[name]
        return forms["unit" if sigma == 1.0 and "unit" in forms else "ordinary"][name]
    if name in ("eq_peeq", "eq_peteq"):
        finite = math.isfinite(el.omegaw.get((cell["r"], cell["i"]), math.inf))
        return forms["destinations" if finite else "ordinary"][name]
    if name in ("eq_zcons", "eq_phip", "eq_uh"):
        one = cell["r"] in dp.cd_regions(b.params, b.params.sets)
        return forms["cobb_douglas" if one else "ordinary"][name]
    if name in ("eq_pfeq", "eq_pfteq"):
        return forms[_kind_of_factor(b.params, cell["r"], cell["f"])][name]
    values = []
    for ref in refs(formula.lhs) + refs(formula.rhs):
        if ref.name in _ELASTICITIES:
            key = tuple(cell[str(i.letter)] for i in ref.index)
            values.append(getattr(b.params.elasticities, ref.name)[key])
    if name == "eq_xaa_activity" and any(v == 0.0 for v in values):
        # with shifters of its own data the block reads the share from another array
        share = "io_param" if b.params.shifts.lambdaio else "p_io"
        return _renamed(forms["zero"][name], {"p_io": share})
    if any(math.isinf(v) for v in values):
        return forms["infinite"][name]
    if "unit" in forms and any(v == 1.0 for v in values):
        return forms["unit"][name]
    s = b.params.shifts
    if s.axp or s.lambdand or s.lambdava or s.lambdaio:
        return forms["shifters"][name]
    return formula


def _kind_of_factor(params: Any, r: str, f: str) -> str:
    """The case of a factor: free between activities, sluggish, or specific to each."""
    el, s = params.elasticities, params.sets
    if f not in s.mf and f not in s.sf:
        return "specific"
    free = math.inf if f in s.mf else -dp.etrae_value(el, r, f, -math.inf)
    return "ordinary" if math.isinf(el.omegaf.get((r, f), free)) else "sluggish"


def _renamed(formula: Formula, names: Mapping[str, str]) -> Formula:
    def new(tree: Tree) -> Tree:
        if isinstance(tree, Ref):
            return replace(tree, name=names.get(tree.name, tree.name))
        if isinstance(tree, Op):
            return replace(tree, args=tuple(new(a) for a in tree.args))
        return replace(tree, body=new(tree.body)) if isinstance(tree, Sum) else tree

    return Formula(new(formula.lhs), new(formula.rhs))
