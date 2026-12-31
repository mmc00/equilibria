"""GTAP v7: the sample base its blocks are described on, and the check of each formula."""

from __future__ import annotations

import copy
import math
import tempfile
from collections.abc import Generator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import replace
from functools import cache
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.babel.har import read_har
from equilibria.babel.har.writer import write_har
from equilibria.blocks.gtap import _derived_params as dp
from equilibria.blocks.gtap.factor import FactorBlock
from equilibria.blocks.gtap.production_supply import ProductionSupplyBlock
from equilibria.blocks.gtap.trade_armington_bilateral import ArmingtonBilateralBlock
from equilibria.equations.fold import generalize
from equilibria.equations.models.levels import gap, random_levels
from equilibria.equations.named import (
    DescribingModel,
    Named,
    NamedDict,
    named_intrinsics,
)
from equilibria.equations.names import Translation
from equilibria.equations.names import originals as names_of_originals
from equilibria.equations.tree import (
    EquationError,
    Formula,
    Op,
    Ref,
    Sum,
    Tree,
    evaluate,
    refs,
)
from equilibria.family.recorder import intrinsic
from equilibria.gtap import ClosureConfig, load
from equilibria.gtap._load import _folder
from equilibria.templates.gtap.gtap_block_model import (
    _IFSUB_REPORT_EQS,
    compose_block_sp,
)

TITLE = "GTAP v7"
BLOCKS: dict[str, type] = {"production": ProductionSupplyBlock}
# The equations that can be asked for alone, and the block that writes each one.
EQUATIONS: dict[str, type] = {
    **dict.fromkeys(
        ("eq_nd", "eq_va", "eq_pxeq", "eq_pndeq", "eq_pvaeq",
         "eq_x", "eq_po", "eq_pp_rai", "eq_peq", "eq_xs"),
        ProductionSupplyBlock,
    ),
    "eq_xfeq": FactorBlock,
    "eq_xaa_activity": ArmingtonBilateralBlock,
}  # fmt: skip

# The forms an equation can take, and when. The first is the one ``show`` prints.
CASES: dict[str, str] = {
    "ordinary": "",
    "zero": "elasticity equal to 0",
    "unit": "elasticity equal to 1",
    "infinite": "infinite elasticity",
    "shifters": "technology shifters in the data",
}

# What the blocks read from dictionaries and not from the model.
_ELASTICITIES: dict[str, tuple[str, ...]] = {
    "sigmap": ("r", "a"),
    "sigmand": ("r", "a"),
    "sigmav": ("r", "a"),
    "omegas": ("r", "a"),
    "sigmas": ("r", "i"),
}
_SHIFTERS: dict[str, tuple[str, ...]] = {"lambdand": ("r", "a")}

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
        ),
        "an elasticity equal to 1 is solved as 1.01",
    ),  # fmt: skip
    "eq_xs": "with an elasticity equal to 1 the equation is not written",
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
    if any(r.name == "c" for f in forms for r in refs(f.lhs) + refs(f.rhs)):
        out.append(
            "w is the share parameter over the sum of the share parameters of the "
            "equation; c is the constant that makes the equation hold at the base prices"
        )
    return out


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


class _Block:
    """One block composed on ``params``, with its names switched on. ``what`` is a block, or
    one equation of it."""

    def __init__(self, what: str, params: Any, closure: Any) -> None:
        params = copy.deepcopy(params)
        params.set_va_subsidy_basis(closure.va_subsidy_basis)
        params.set_unit_sigma(closure.unit_sigma)
        self.params, self.unit_sigma = params, closure.unit_sigma
        self.model = compose_block_sp(
            params, params.sets, closure, list(params.sets.r)[-1]
        )[0]
        owner = (BLOCKS | EQUATIONS)[what].__name__ + "."
        manager = self.model.equation_manager
        self.equations = {
            n: manager.get(n)
            for n in manager.list_equations()
            if type(manager.get(n)).__qualname__.startswith(owner)
            and (what in BLOCKS or n == what)
        }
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
        el, sh = self.params.elasticities, self.params.shifts
        places = [(el, n, d) for n, d in _ELASTICITIES.items()]
        places += [(sh, n, d) for n, d in _SHIFTERS.items()]
        plain = [getattr(o, n) for o, n, _ in places]
        coefficients = dp.cd_coefficients
        try:
            for (o, n, d), data in zip(places, plain, strict=True):
                setattr(o, n, NamedDict(n, d, data))
            dp.cd_coefficients = self._cd_coefficients(coefficients)
            with named_intrinsics():
                yield
        finally:
            dp.cd_coefficients = coefficients
            for (o, n, _), data in zip(places, plain, strict=True):
                setattr(o, n, data)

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
                ref = Ref("w" if single else f"w{n}", r[0].index)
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
    sets = {n: getattr(model, n) for n in b.model.set_manager.list_sets()}
    out: dict[str, Formula] = {}
    with b.named():
        for name in b.equations:
            forms = {}
            for cell in b.cells(name):
                row = b.describe(name, model, cell)
                if row is None:
                    raise EquationError(f"{name}: no equation in {cell} of the sample")
                forms.setdefault(generalize(row, cell, sets), cell)
            if len(forms) != 1:
                raise EquationError(
                    f"{name}: it has {len(forms)} forms in the {case} case, "
                    f"in {list(forms.values())}"
                )
            out[name] = next(iter(forms))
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
    recorded, model = random_levels(b.model)
    sets = {n: getattr(model, n) for n in b.model.set_manager.list_sets()}
    gaps: dict[str, float] = {}
    for name in b.equations:
        rows = {}
        with named_intrinsics(intrinsic):
            for cell in b.cells(name):
                idx = tuple(cell.values())
                row = b.equations[name].build_expression(recorded, idx)
                if row is not None:
                    rows[idx] = (cell, row.evaluate())
        if not rows:
            raise EquationError(f"{name}: no cell of the data has it, nothing to check")
        with b.named():
            for cell, _ in rows.values():
                b.describe(name, model, cell)  # fills b.computed
        worst = 0.0
        for cell, truth in rows.values():
            formula = (replace_formulas or {}).get(name) or _form_of_cell(
                name, forms, b, cell
            )
            try:
                left, right = (
                    evaluate(side, cell, lambda n, k: _look(b, model, n, k), sets)
                    for side in (formula.lhs, formula.rhs)
                )
            except (ArithmeticError, ValueError):  # 0 to a negative power, log of 0
                worst = math.inf
                continue
            worst = max(worst, gap(left, right, truth))
        gaps[name] = worst
    return gaps


def _look(
    b: _Block, model: DescribingModel, name: str, labels: tuple[str, ...]
) -> float:
    if name in _ELASTICITIES:
        return float(getattr(b.params.elasticities, name)[labels])
    if name in _SHIFTERS:
        return float(getattr(b.params.shifts, name).get(labels, 1.0))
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


def _renamed(formula: Formula, names: Mapping[str, str]) -> Formula:
    def new(tree: Tree) -> Tree:
        if isinstance(tree, Ref):
            return replace(tree, name=names.get(tree.name, tree.name))
        if isinstance(tree, Op):
            return replace(tree, args=tuple(new(a) for a in tree.args))
        return replace(tree, body=new(tree.body)) if isinstance(tree, Sum) else tree

    return Formula(new(formula.lhs), new(formula.rhs))
