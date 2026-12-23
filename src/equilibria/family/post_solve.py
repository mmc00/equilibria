"""What the multiperiod driver does around a solve, on arrays (no Pyomo model).

The post-solve leaves each period in a state the next period's steps read.
After the Newton solve of a period (or, for the base, in place of it) it runs, in order:

* the writeback of the solution into the squared columns (``path_capi``: ``set_value``
  of every free variable of the NLP);
* for the shock under ifSUB, ``_recompute_ifsub_report_vars``: the report variables the
  closure fixed are rewritten from the solved values;
* ``_solve_welfare_tail``: each muted welfare row (inactive, its variable fixed) is
  solved for its variable, with ``pyomo.util.calc_var_value.calculate_variable_from_
  constraint`` ported here (``calculate_variable``);
* for the shock with ``code == 1``, ``check_endowment_shock_entered``;
* ``freeze_period``: every variable of the period fixed at its level;
* the ``pabs`` pins (``pabs[r, base] = 1``; ``pabs[r, check]`` at its level), which only
  act if ``freeze_period`` left a cell free.

The functions modify ``mp`` in place: callers pass the copy ``prep_square.square``
returns, which carries the closure fixings, deactivated rows and 1e-3 floors that Pyomo
leaves on its model. Rows are evaluated from the single-period recording
(``FamilyBackend.records``): the same expressions the Pyomo rows have, over the levels
of ``mp``. Evaluation follows Pyomo's: plain Python arithmetic over the nodes (so a
negative base to a fractional power is complex, as there), ``value(..., exception=False)``
suppressing only ``ValueError`` and ``TypeError``.
"""

from __future__ import annotations

import logging
import math
import weakref
from collections.abc import Callable
from typing import Any

import numpy as np

from equilibria.family.mp_arrays import MPArrays, Squared
from equilibria.family.recorder import Node
from equilibria.family.sp_arrays import period_table

_log = logging.getLogger(__name__)

# u depends on ug/us (and the live uh), so it goes last (``_WELFARE_SOLVE_ORDER``).
WELFARE_SOLVE_ORDER = (
    ("eq_ug", "ug"),
    ("eq_us", "us"),
    ("eq_ev", "ev"),
    ("eq_cv", "cv"),
    ("eq_u", "u"),
)
_INVALID = (complex, type(None))  # Pyomo's ``_invalid_types``


class IterationLimitError(RuntimeError):
    """Pyomo's ``IterationLimitError``: a plain ``RuntimeError`` subclass, so the Newton
    failure that is not this (a vanishing derivative) is not caught by the welfare tail."""


# ── Writeback ───────────────────────────────────────────────────────────────


def _split(name: str) -> tuple[str, tuple]:
    comp, _, rest = name.partition("[")
    return comp, tuple(rest[:-1].split(",")) if rest else ()


def writeback(mp: MPArrays, sq: Squared, x: np.ndarray) -> int:
    """``set_value`` of the solution into the squared columns (all of them free).
    Returns the count written. A column ``mp`` lacks raises ``KeyError``."""
    if len(x) != len(sq.col_names):
        raise ValueError(f"{len(x)} values for {len(sq.col_names)} columns")
    xs = np.asarray(x, dtype=float)
    for comp, var, cols, pos in _writeback_plan(mp, sq):
        var.value[pos] = xs[cols]
    return len(x)


def _writeback_plan(mp: MPArrays, sq: Squared) -> list[tuple[str, Any, Any, Any]]:
    """``(var, its arrays, columns of sq, cell positions)`` per variable, in first
    appearance order. Kept on ``sq`` while its ``col_names`` and the arrays of ``mp``
    are the same objects (``Squared`` says not to mutate the names)."""
    hit = sq.__dict__.get("_writeback_plan")
    if (
        hit is not None
        and hit[0] is sq.col_names
        and hit[1] is mp
        and all(mp.vars.get(comp) is var for comp, var, _, _ in hit[2])
    ):
        return hit[2]
    plan = _plan_from_ids(mp, sq)
    if plan is None:
        plan = _plan_from_names(mp, sq)
    sq.__dict__["_writeback_plan"] = (sq.col_names, mp, plan)
    return plan


def _plan_from_ids(mp: MPArrays, sq: Squared) -> list | None:
    """The plan from ``sq.ids`` (``CellIndex`` ids: variable ``n``'s cells are
    ``var_off[n] + position``), without the name strings; ``None`` when ``sq`` has no
    ids for ``mp``'s keys."""
    ids = sq.ids
    if ids is None or not ids.index.fits(mp):
        return None
    gid = ids.col_gid
    if len(gid) != len(sq.col_names) or (gid < 0).any():
        return None
    names = list(ids.index.var_off)
    offs = np.fromiter(ids.index.var_off.values(), dtype=np.int64, count=len(names))
    vi = np.searchsorted(offs, gid, side="right") - 1
    pos = gid - offs[vi]
    order = np.argsort(vi, kind="stable")  # by variable, columns ascending inside
    uniq, first, counts = np.unique(vi, return_index=True, return_counts=True)
    groups = dict(
        zip(uniq.tolist(), np.split(order, np.cumsum(counts)[:-1]), strict=True)
    )
    plan = []
    for k in np.sort(first).tolist():  # variables in first appearance order
        v = int(vi[k])
        cols = groups[v].astype(np.int64)
        plan.append((names[v], mp.vars[names[v]], cols, pos[cols]))
    return plan


def _plan_from_names(mp: MPArrays, sq: Squared) -> list:
    by_var: dict[str, tuple[list[int], list[int]]] = {}
    for j, name in enumerate(sq.col_names):
        comp, key = _split(name)
        v = mp.var(comp)
        cols, pos = by_var.setdefault(comp, ([], []))
        cols.append(j)
        pos.append(v.pos(key))
    plan = [
        (
            comp,
            mp.vars[comp],
            np.array(cols, dtype=np.int64),
            np.array(pos, dtype=np.int64),
        )
        for comp, (cols, pos) in by_var.items()
    ]
    return plan


# ── freeze_period and the pabs pins ─────────────────────────────────────────


def freeze_period(mp: MPArrays, period: str) -> int:
    """Fix every Var cell of ``period`` at its level (``iterloop.gms`` holdfixed).

    Returns the number of cells fixed. Pyomo fixes a cell with no value at 1.0; a cell
    of ``mp`` always has one (NaN is a level, kept)."""
    n = 0
    for v in mp.vars.values():
        sel = v.period == period
        v.fixed[sel] = True
        n += int(sel.sum())
    return n


def pin_pabs(mp: MPArrays, period: str, regions: list[str]) -> None:
    """The driver's pins after ``freeze_period``: ``pabs[r, base]`` fixed at 1, and
    ``pabs[r, check]`` at its level (1.0 if that is falsy: 0 or no value). A cell
    ``freeze_period`` already fixed is left alone, so this is a no-op after it."""
    pabs = mp.vars.get("pabs")
    if pabs is None:
        return
    tab = period_table(pabs, period)
    for r in regions:
        i = tab.get((r,))
        if i is None or pabs.fixed[i]:
            continue
        if period == "base":
            pabs.value[i] = 1.0
        else:
            val = pabs.value[i]
            pabs.value[i] = float(val or 1.0)
        pabs.fixed[i] = True


# ── Row evaluation over the levels of mp ────────────────────────────────────


class Levels:
    """Level of a recording leaf ``(var, flat)`` at ``period``: a Var cell of ``mp`` or a
    mutable Parameter of ``state``. ``override`` replaces one leaf (the unknown)."""

    def __init__(self, mp: MPArrays, backend: Any, state: Any, period: str):
        self.mp, self.backend, self.state, self.period = mp, backend, state, period
        self._cells: dict[tuple[str, int], tuple[np.ndarray, int]] = {}
        self.override: dict[tuple[str, int], Any] = {}

    def key(self, name: str, flat: int) -> tuple:
        doms = self.backend.var_domains[name]
        shape = tuple(len(self.backend.sets[d]) for d in doms)
        idx = np.unravel_index(flat, shape) if doms else ()
        return tuple(
            self.backend.sets[d][int(i)] for d, i in zip(doms, idx, strict=True)
        )

    def flat(self, name: str, key: tuple) -> int:
        doms = self.backend.var_domains[name]
        pos = [self.backend.sets[d].index(e) for d, e in zip(doms, key, strict=True)]
        shape = tuple(len(self.backend.sets[d]) for d in doms)
        return int(np.ravel_multi_index(pos, shape)) if doms else 0

    def __call__(self, name: str, flat: int) -> Any:
        k = (name, flat)
        if k in self.override:
            return self.override[k]
        hit = self._cells.get(k)
        if hit is None:
            if name in self.backend.param_domains:
                data = self.state.find_component(name).data
                hit = (np.asarray(data, dtype=float).ravel(), flat)
            else:
                v = self.mp.var(name)
                hit = (v.value, v.pos((*self.key(name, flat), self.period)))
            self._cells[k] = hit
        arr, i = hit
        return float(arr[i])


def _sum(items: list) -> Any:
    """Pyomo's ``SumExpression._apply_operation``."""
    it = iter(items)
    return sum(it, start=next(it))


def evaluate(x: Any, lv: Callable[[str, int], Any]) -> Any:
    """``Node.evaluate`` as Pyomo's visitor does it, leaves from ``lv``."""
    if not isinstance(x, Node):
        return float(x)
    op, a = x.op, x.args
    if op == "v":
        return lv(a[0], a[1])
    if op == "add":
        return _sum([evaluate(c, lv) for c in a[: x._n]])
    if op == "mul":
        return evaluate(a[0], lv) * evaluate(a[1], lv)
    if op == "div":
        return evaluate(a[0], lv) / evaluate(a[1], lv)
    if op == "pow":
        return evaluate(a[0], lv) ** evaluate(a[1], lv)
    if op == "neg":
        return -evaluate(a[0], lv)
    if op == "sqrt":
        return math.sqrt(evaluate(a[0], lv))
    if op == "log":
        return math.log(evaluate(a[0], lv))
    if op == "exp":
        return math.exp(evaluate(a[0], lv))
    raise NotImplementedError(f"post-solve row evaluation: {op!r}")


def _dual(x: Any, lv: Callable[[str, int], Any], wrt: tuple[str, int]) -> tuple:
    """(value, d value / d leaf ``wrt``) by forward mode: the exact derivative Pyomo's
    symbolic differentiation gives."""
    if not isinstance(x, Node):
        return float(x), 0.0
    op, a = x.op, x.args
    if op == "v":
        return lv(a[0], a[1]), (1.0 if (a[0], a[1]) == wrt else 0.0)
    if op == "add":
        parts = [_dual(c, lv, wrt) for c in a[: x._n]]
        return _sum([p[0] for p in parts]), _sum([p[1] for p in parts])
    if op == "mul":
        (u, du), (w, dw) = _dual(a[0], lv, wrt), _dual(a[1], lv, wrt)
        return u * w, du * w + u * dw
    if op == "div":
        (u, du), (w, dw) = _dual(a[0], lv, wrt), _dual(a[1], lv, wrt)
        return u / w, (du * w - u * dw) / w**2
    if op == "pow":
        (u, du), (w, dw) = _dual(a[0], lv, wrt), _dual(a[1], lv, wrt)
        val = u**w
        d = w * u ** (w - 1) * du if dw == 0 else val * (dw * math.log(u) + w * du / u)
        return val, d
    if op == "neg":
        u, du = _dual(a[0], lv, wrt)
        return -u, -du
    u, du = _dual(a[0], lv, wrt)
    if op == "sqrt":
        r = math.sqrt(u)
        return r, du / (2.0 * r)
    if op == "log":
        return math.log(u), du / u
    if op == "exp":
        r = math.exp(u)
        return r, r * du
    raise NotImplementedError(f"post-solve row derivative: {op!r}")


def _body_upper(res: Any) -> tuple[Callable[[Callable], Any], float]:
    """Pyomo's (body, upper) of ``lhs == rhs``: a constant right-hand side is the bound
    (``sum(terms) == 1.0``), otherwise the body is ``lhs - rhs`` and the bound 0."""
    lhs, rhs = res.lhs, res.rhs
    if not isinstance(rhs, Node):
        return (lambda lv: evaluate(lhs, lv)), float(rhs)
    return (lambda lv: evaluate(lhs, lv) - evaluate(rhs, lv)), 0.0


def row_residual(res: Any, lv: Callable[[str, int], Any]) -> Any:
    """``value(row.body) - value(row.upper)``."""
    body, upper = _body_upper(res)
    return body(lv) - upper


def _no_exception(fn: Callable[[], Any]) -> Any:
    """``value(expr, exception=False)``: ``ValueError`` and ``TypeError`` give ``None``."""
    try:
        return fn()
    except (ValueError, TypeError):
        return None


# ── calculate_variable_from_constraint ──────────────────────────────────────


def calculate_variable(
    x0: float,
    body: Callable[[Any], Any],
    deriv: Callable[[Any], Any],
    upper: float,
    *,
    appears: bool = True,
    eps: float = 1e-8,
    iterlim: int = 1000,
    linesearch: bool = True,
    alpha_min: float = 1e-8,
) -> Any:
    """``pyomo.util.calc_var_value.calculate_variable_from_constraint`` for one variable.

    ``body(x)`` is the constraint body with the variable at ``x`` and ``deriv(x)`` its
    derivative there; the constraint is ``body == upper``. Same steps: the guess that
    assumes a unit coefficient, the secant (linear) solution, then Newton with the
    backtracking line search. Returns the variable's final value. ``ValueError`` (the
    variable does not appear; a complex residual; a derivative ~0 at the start),
    ``ArithmeticError`` (a division by zero or overflow while evaluating) and
    ``IterationLimitError`` are the failures the caller treats as "no solution";
    ``RuntimeError`` (a vanishing derivative inside the loop) is not one of them."""
    orig = x0
    x1 = x0
    residual_1 = body(x1)
    residual_2: Any
    body_val: Any
    try:
        v = x1 - (residual_1 - upper)
        residual_2 = _no_exception(lambda: body(v))
    except OverflowError:
        residual_2 = None

    if residual_2.__class__ not in _INVALID:
        if abs(residual_2 - upper) < eps:  # ty: ignore[unsupported-operator]
            return v
        x2 = v
        slope = float(residual_1 - residual_2) / (x1 - x2)
        intercept = (residual_1 - upper) - slope * x1
        if slope:
            v = -intercept / slope
            try:
                body_val = _no_exception(lambda: body(v))
            except OverflowError:
                body_val = None
            if (
                body_val.__class__ not in _INVALID and abs(body_val - upper) < eps  # ty: ignore[unsupported-operator]
            ):
                return v

    # The variable appears nonlinearly: Newton from the initial value.
    v = orig
    if not appears:
        raise ValueError("variable derivative == 0 in the constraint, cannot solve")
    fp0 = deriv(v)
    if abs(fp0) < 1e-12:
        raise ValueError("derivative of the constraint is ~0 at the initial value")

    iter_left = iterlim
    fk = residual_1 - upper
    while abs(fk) > eps and iter_left:
        iter_left -= 1
        if not iter_left:
            raise IterationLimitError("iteration limit reached")
        xk = v
        fk = body(xk) - upper
        if fk.__class__ in _INVALID and fk is not None:
            raise ValueError("Complex numbers are not allowed in Newton's method.")
        fpk = deriv(xk)
        if abs(fpk) < 1e-12:
            raise RuntimeError("derivative of the constraint ~0 in Newton's method")
        pk = -fk / fpk
        alpha = 1.0
        v = xk + alpha * pk
        if linesearch:
            c1 = 0.999  # ensure sufficient progress
            while alpha > alpha_min:
                try:
                    fkp1 = _no_exception(lambda: body(v) - upper)
                    if fkp1.__class__ in _INVALID:
                        fkp1 = None
                    if fkp1 is not None and fkp1**2 < c1 * fk**2:
                        fk = fkp1
                        break
                except OverflowError:
                    pass
                alpha /= 2.0
                v = xk + alpha * pk
            if alpha <= alpha_min:
                raise IterationLimitError("line search iteration limit reached")
    return v


# ── The welfare tail ────────────────────────────────────────────────────────


def _records(backend: Any, family: str) -> dict[tuple, Any]:
    cache = backend.__dict__.setdefault("_post_solve_records", {})
    if family not in cache:
        cache[family] = {tuple(idx): res for idx, res in backend.records[family]}
    return cache[family]


def solve_welfare_tail(
    mp: MPArrays, backend: Any, state: Any, period: str
) -> tuple[int, list[str]]:
    """Solve each row muted by the recipe for its own variable (``_solve_welfare_tail``).

    Applies to inactive rows of ``period`` whose variable is fixed; the row stays off and
    the variable fixed. A row with no solution (``ValueError``, ``ArithmeticError``,
    ``IterationLimitError``) leaves its variable NaN. Returns the number solved and the
    names left undefined."""
    n = 0
    undefined: list[str] = []
    lv = Levels(mp, backend, state, period)
    for eqn, vn in WELFARE_SOLVE_ORDER:
        row, var = mp.rows.get(eqn), mp.vars.get(vn)
        if row is None or var is None:
            continue
        recs = _records(backend, eqn)
        vtab = period_table(var, period)
        for key, ir in period_table(row, period).items():
            j = vtab.get(key)
            if row.active[ir] or j is None or not var.fixed[j]:
                continue
            res = recs[key]
            unknown = (vn, lv.flat(vn, key))
            body, upper = _body_upper(res)

            def f(x, body=body, unknown=unknown):
                lv.override[unknown] = x
                return body(lv)

            def df(x, res=res, unknown=unknown):
                lv.override[unknown] = x
                d = _dual(res.lhs, lv, unknown)[1]
                if isinstance(res.rhs, Node):
                    d = d - _dual(res.rhs, lv, unknown)[1]
                return d

            leaves = set(res.lhs.var_leaves() if isinstance(res.lhs, Node) else [])
            if isinstance(res.rhs, Node):
                leaves |= set(res.rhs.var_leaves())
            try:
                var.value[j] = calculate_variable(
                    float(var.value[j]),
                    f,
                    df,
                    upper,
                    appears=unknown in leaves,
                )
                n += 1
            except (ValueError, ArithmeticError, IterationLimitError):
                var.value[j] = float("nan")
                undefined.append(mp.name(vn, j))
            finally:
                lv.override.pop(unknown, None)
    if undefined:
        _log.warning(
            "%s period: welfare undefined (no real solution), set to NaN: %s",
            period,
            ", ".join(undefined),
        )
    return n, undefined


# ── ifSUB report variables ──────────────────────────────────────────────────


_MARGIN_CACHE: dict[int, tuple[Any, dict[str, tuple[int, dict]]]] = {}


def mp_margin_params(params: Any, sets: Any) -> dict[str, tuple[int, dict]]:
    """The ``tmarg`` and ``amgm`` Params of the multiperiod Pyomo model
    (``GTAPMultiPeriodModel.build_sets``): ``{name: (number of indices, {key: value})}``,
    0.0 where absent (the Param default). Same formulas as there, which fall back to
    ``vxmd`` for the trade base where ``vxsb`` is 0 (``tmarg_data`` does not).

    Benchmark data only, so it is built once per ``params.benchmark`` (and ``sets``)
    and the same dicts are returned to every caller, who must not change them. The
    cache assumes the benchmark is not edited after the first call (its only writer,
    ``gtap_parity_pipeline``, fills it at load); it is dropped when the benchmark is
    collected."""
    bm = params.benchmark
    hit = _MARGIN_CACHE.get(id(bm))
    if hit is not None and hit[0] is sets:
        return hit[1]
    out = _margin_params(bm, sets)
    try:
        weakref.finalize(bm, _MARGIN_CACHE.pop, id(bm), None)
    except TypeError:  # not weak-referenceable: no cache
        return out
    _MARGIN_CACHE[id(bm)] = (sets, out)
    return out


def _margin_params(bm: Any, sets: Any) -> dict[str, tuple[int, dict]]:
    def floats(name: str) -> dict:
        d = getattr(bm, name, None)
        return {} if d is None else {k: float(v or 0.0) for k, v in d.items()}

    vtwr, vcif, vfob = floats("vtwr"), floats("vcif"), floats("vfob")
    vxsb, vxmd = floats("vxsb"), floats("vxmd")
    has_vxmd = hasattr(bm, "vxmd")
    M = list(sets.m)
    tmarg: dict = {}
    amgm: dict = {}
    for r in sets.r:
        for i in sets.i:
            for rp in sets.rp if hasattr(sets, "rp") else sets.r:
                key = (r, i, rp)
                flows = [vtwr.get((r, i, rp, mg), 0.0) for mg in M]
                vtwr_total = sum(flows)
                xw_bench = vxsb.get(key, 0.0)
                if xw_bench <= 0.0 and has_vxmd:
                    xw_bench = vxmd.get(key, 0.0)
                tmarg[key] = (
                    max(vcif.get(key, 0.0) - vfob.get(key, 0.0), 0.0)
                    / max(xw_bench, 1e-12)
                    if xw_bench > 0.0
                    else 0.0
                )
                if vtwr_total > 0.0:
                    for mg, flow in zip(M, flows, strict=True):
                        amgm[(mg, r, i, rp)] = flow / vtwr_total
    return {"tmarg": (3, tmarg), "amgm": (4, amgm)}


_TRADE_PARAM_CACHE: dict[int, tuple[Any, Any, tuple, dict]] = {}


def _trade_param_cells(
    params: Any, mp_params: dict, cells: list[tuple], M: list[str], _param: Callable
) -> dict[str, Any]:
    """The Params of the trade-price formulas over ``cells``: ``amgm`` per margin,
    ``rtxs``, ``tmarg``, ``mtax`` and ``chipm``, the 0 / 1 defaults applied. They read
    no level, so they are built once per ``params.benchmark`` and ``params.taxes`` (and
    cells); as ``mp_margin_params``, the arrays are shared and must not be changed."""
    bm, tx = params.benchmark, params.taxes
    key = tuple(cells)
    hit = _TRADE_PARAM_CACHE.get(id(bm))
    if hit is not None and hit[0] is tx and hit[1] is mp_params and hit[2] == key:
        return hit[3]

    def params_cell(fn):
        return np.fromiter((fn(c) for c in cells), np.float64, len(cells))

    amgm_mp = mp_params["amgm"][1]
    amgm = {}
    for mm in M:
        if hasattr(bm, "amgm"):
            amgm[mm] = params_cell(lambda c, mm=mm: _param(bm.amgm, (mm, *c)))
        else:
            amgm[mm] = params_cell(lambda c, mm=mm: amgm_mp.get((mm, *c), 0.0))
    if hasattr(tx, "rtxs"):
        rtxs = params_cell(lambda c: _param(tx.rtxs, c))
    else:
        rtxs = np.zeros(len(cells))
    # tmarg is dim-3 (no period axis); its dim-4 fallback is always the 0.0 default.
    tmarg = params_cell(lambda c: mp_params["tmarg"][1].get(c, 0.0))
    tmarg[tmarg == 0.0] = 0.0
    if hasattr(tx, "mtax"):
        mtax = params_cell(lambda c: _param(tx.mtax, (c[2], c[1])))
    else:
        mtax = np.zeros(len(cells))
    if hasattr(bm, "chipm"):
        chipm = params_cell(lambda c: _param(bm.chipm, c, 1.0))
        chipm[chipm == 0.0] = 1.0  # ``or 1.0``
    else:
        chipm = np.ones(len(cells))
    out = {"amgm": amgm, "rtxs": rtxs, "tmarg": tmarg, "mtax": mtax, "chipm": chipm}
    try:
        weakref.finalize(bm, _TRADE_PARAM_CACHE.pop, id(bm), None)
    except TypeError:  # not weak-referenceable: no cache
        return out
    _TRADE_PARAM_CACHE[id(bm)] = (tx, mp_params, key, out)
    return out


def recompute_ifsub_report_vars(
    mp: MPArrays, params: Any, state: Any, period: str
) -> int:
    """``_recompute_ifsub_report_vars``: pfa / pfy / pp_rai / pwmg / pefob / pmcif / pm
    of ``period`` rewritten from the solved levels, as GAMS ``postsim`` recomputes them.

    Reads and writes as Pyomo does, key by key: a Var key carries the period, a cell or
    component the model lacks gives the default (reads) or is skipped (writes), and the
    Params ``tmarg`` / ``amgm`` are the multiperiod model's own (``mp_margin_params``).
    The formulas are the driver's (``pp_rai = p_rai``; the factor wedge from the
    benchmark), which are not the ``M_*`` macros of the closure. Returns the cells
    written."""
    from equilibria.templates.gtap.pyomo_ops import benchmark_factor_wedge

    sets = state.sets
    R, A, I, F = (list(sets[k]) for k in ("r", "a", "i", "f"))
    M = list(sets["m"]) if "m" in sets else []
    mp_params = mp_margin_params(params, params.sets)
    tabs: dict[str, dict[tuple, int] | None] = {}

    def tab(comp: str):
        if comp not in tabs:
            v = mp.vars.get(comp)
            tabs[comp] = None if v is None else period_table(v, period)
        return tabs[comp]

    def _pv(comp, key, default=0.0):
        if comp in mp_params:
            ndim, data = mp_params[comp]
            return data.get(key, 0.0) if len(key) == ndim else default
        t = tab(comp)
        if t is None or not key or key[-1] != period:
            return default
        i = t.get(key[:-1])
        return default if i is None else float(mp.vars[comp].value[i])

    def _param(d, key, default=0.0):
        v = d.get(key)
        if v is None and len(key) == 3:
            v = d.get((key[2], key[1], key[0]))  # transposed tolerance
        return float(v or default)

    n = 0

    def _force(comp, key, val) -> bool:
        nonlocal n
        t = tab(comp)
        i = None if t is None or key[-1] != period else t.get(key[:-1])
        if i is None:
            return False
        mp.vars[comp].value[i] = val
        n += 1
        return True

    _pfa_wedge = benchmark_factor_wedge(params)

    # --- factor prices: pfa, pfy ---
    if tab("pf") is not None:
        for r in R:
            for f in F:
                for a in A:
                    pf = _pv("pf", (r, f, a, period), None)
                    if pf is None:
                        continue
                    kappaf = _pv("kappaf", (r, f, a, period))
                    _force("pfa", (r, f, a, period), pf * (1.0 + _pfa_wedge(r, f, a)))
                    _force("pfy", (r, f, a, period), pf * (1.0 - kappaf))

    # --- producer price: pp_rai ---
    if tab("p_rai") is not None and tab("pp_rai") is not None:
        for r in R:
            for a in A:
                for i in I:
                    p_rai = _pv("p_rai", (r, a, i, period), None)
                    if p_rai is None:
                        continue
                    _force("pp_rai", (r, a, i, period), p_rai)

    # --- trade prices: pwmg, pefob, pmcif, pm ---
    # Whole arrays over the (r, i, rp) cells with a ``pe``, in the loop order and with
    # the operation order of the cell formulas, so every value is the same float.
    pe_t = tab("pe")
    if pe_t is not None:
        cells = [(r, i, rp) for r in R for i in I for rp in R if (r, i, rp) in pe_t]

        def per_cell(comp, keys, default=0.0):
            t = tab(comp)
            out = np.full(len(keys), default, dtype=np.float64)
            if t is None:
                return out
            idx = np.fromiter((t.get(k, -1) for k in keys), np.int64, len(keys))
            ok = idx >= 0
            out[ok] = mp.vars[comp].value[idx[ok]]
            return out

        fixed = _trade_param_cells(params, mp_params, cells, M, _param)
        pe = per_cell("pe", cells)
        pwmg = np.zeros(len(cells))
        for mm in M:
            amgm = fixed["amgm"][mm]
            ptmg = _pv("ptmg", (mm, period))
            lam = per_cell("lambdamg", [(mm, *c) for c in cells], 1.0)
            lam[lam == 0.0] = 1.0  # ``or 1.0``
            pwmg = pwmg + amgm * ptmg / (lam + 1e-12)
        rtxs = fixed["rtxs"]
        etax = per_cell("etax", [(r, i) for r, i, _ in cells])
        pefob = (1.0 + rtxs + etax) * pe
        pmcif = pefob + pwmg * fixed["tmarg"]
        imptx = per_cell("imptx", cells)
        pm = (1.0 + imptx + fixed["mtax"]) * pmcif / (fixed["chipm"] + 1e-12)
        for vn, vals in (
            ("pwmg", pwmg),
            ("pefob", pefob),
            ("pmcif", pmcif),
            ("pm", pm),
        ):
            t = tab(vn)
            if t is None:
                continue
            idx = np.fromiter((t.get(c, -1) for c in cells), np.int64, len(cells))
            ok = idx >= 0
            mp.vars[vn].value[idx[ok]] = vals[ok]
            n += int(ok.sum())
    return n


# ── The endowment shock check ───────────────────────────────────────────────


def shocked_cells(mp: MPArrays, name: str) -> list[tuple]:
    """Keys (period last) of the ``shock`` cells of instrument ``name`` that differ from
    their ``check`` value (``shocks._shocked_cells``), endogenous ``@overwrite`` cells
    excluded."""
    from equilibria.templates.gtap.instruments import is_free_cell

    if name not in mp.exogenous or name not in mp.vars:
        return []
    v = mp.vars[name]
    libres = mp.endogenous_instrument_cells.get(name)
    chk = period_table(v, "check")
    out = []
    for cell, i in period_table(v, "shock").items():
        key = (*cell, "shock")
        if libres and is_free_cell(key, libres):
            continue
        j = chk.get(cell)
        if j is not None and float(v.value[i]) != float(v.value[j]):
            out.append(key)
    return out


def check_endowment_shock_entered(mp: MPArrays, backend: Any, state: Any) -> None:
    """After a converged solve, ``RuntimeError`` if an endowment shock (``aft``) did not
    reach the solution. Evaluates the ``xft = aft * (pft / pabs) ** etaf`` row of the
    shock (active or not) at the shocked ``aft``: with ``etaf = 0`` that is exactly "xft
    moved the shock's factor"."""
    if "eq_xfteq" not in mp.rows:
        return
    eq = period_table(mp.rows["eq_xfteq"], "shock")
    recs = _records(backend, "eq_xfteq")
    lv = Levels(mp, backend, state, "shock")
    for k in shocked_cells(mp, "aft"):
        cell = k[:-1]
        if cell not in eq:
            continue
        resid = float(row_residual(recs[cell], lv))
        xft = float(mp.var("xft").value[mp.var("xft").pos(k)])
        if abs(resid) > 1e-6 * max(1.0, abs(xft)):
            aft = mp.var("aft")
            raise RuntimeError(
                f"aft{tuple(cell)} = {aft.value[aft.pos(k)]} but eq_xfteq{k} is off "
                f"by {resid:.3e} (xft = {xft}): the shock did not enter the solution"
            )


# ── The driver's sequence ───────────────────────────────────────────────────


def post_solve(
    mp: MPArrays,
    period: str,
    *,
    backend: Any,
    state: Any,
    params: Any,
    regions: list[str],
    if_sub: bool,
    sq: Squared | None = None,
    x: np.ndarray | None = None,
    code: int = 1,
) -> MPArrays:
    """The steps after the solve of ``period`` (``mp`` modified and returned).

    ``base`` is not solved (``skip_base_solve``): pass no ``sq`` / ``x``. Check and
    shock write the solution ``x`` of ``sq`` back first; the shock then recomputes the
    ifSUB report variables (``if_sub``), solves the welfare tail, and, when ``code`` is
    1, checks the endowment shock entered. Every period ends with ``freeze_period`` and
    the ``pabs`` pins."""
    if (sq is None) != (x is None):
        raise ValueError("sq and x go together")
    if period == "base":
        if sq is not None:
            raise ValueError("the base is not solved: no sq / x")
    elif sq is None:
        raise ValueError(f"{period}: the solution (sq, x) is required")
    if sq is not None and x is not None:
        writeback(mp, sq, x)
    if period == "shock" and if_sub:
        recompute_ifsub_report_vars(mp, params, state, "shock")
    solve_welfare_tail(mp, backend, state, period)
    if period == "shock" and code == 1:
        check_endowment_shock_entered(mp, backend, state)
    freeze_period(mp, period)
    if period != "shock":
        pin_pabs(mp, period, regions)
    return mp


__all__ = [
    "WELFARE_SOLVE_ORDER",
    "calculate_variable",
    "check_endowment_shock_entered",
    "freeze_period",
    "pin_pabs",
    "post_solve",
    "recompute_ifsub_report_vars",
    "solve_welfare_tail",
    "writeback",
]
