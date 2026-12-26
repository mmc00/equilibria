"""The multiperiod GTAP state on arrays, and the squared system the solver receives.

``MPArrays`` holds, per Var component, every cell of every period (value, fixed,
lb, ub) and, per Constraint component, every cell's active flag: what the Pyomo
``ConcreteModel`` carries for the period preparation, without expressions. Cells
keep their Pyomo index tuples (period last), so names match Pyomo's.

``MPArrays.build`` makes that state straight from the composed single-period state
(``compose_block_state``), replacing the reflection ``build_block_model`` runs over a
Pyomo model; ``tests/family/test_mp_build.py`` ties it to the photo of the Pyomo model.

``Squared`` is the per-period system right before Newton: active rows and free
columns in paired order, plus every cell of the active period. ``compare`` is the
parity rule of the array port: same rows, same columns, same cells (1e-9
relative, identical fixed flags) and a VALID pairing, not an identical one (see
``compare``).
"""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, cast

import numpy as np

from equilibria.family.labels import PeriodKeys, RowKeys

RTOL = 1e-9


def _period_array(keys: Any) -> np.ndarray:
    if isinstance(keys, (PeriodKeys, RowKeys)):
        return keys.period_array()
    return np.array([k[-1] if k else "" for k in keys], dtype=object)


@dataclass
class VarArr:
    keys: Sequence[tuple]
    value: np.ndarray
    fixed: np.ndarray
    lb: np.ndarray
    ub: np.ndarray
    period: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.period = _period_array(self.keys)
        self._pos: dict[tuple, int] | None = None

    def pos(self, key: tuple) -> int:
        """Position of a cell; ``KeyError`` names it if it does not exist."""
        if isinstance(self.keys, PeriodKeys):
            i = self.keys.find(key)
            if i < 0:
                raise KeyError(key)
            return i
        if self._pos is None:
            self._pos = {k: i for i, k in enumerate(self.keys)}
        return self._pos[key]


@dataclass
class RowArr:
    keys: Sequence[tuple]
    active: np.ndarray
    period: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.period = _period_array(self.keys)


def _name(comp: str, key: tuple) -> str:
    return f"{comp}[{','.join(key)}]" if key else comp


@dataclass
class MPArrays:
    vars: dict[str, VarArr]
    rows: dict[str, RowArr]
    # What ``build_block_model`` leaves on the Pyomo model besides Vars and Constraints.
    exogenous: frozenset = frozenset()  # registered ShockBlock instruments
    endogenous_instrument_cells: dict = field(default_factory=dict)
    targets: dict = field(default_factory=dict)
    shock_rows: frozenset = frozenset()
    fctts: Any = None
    residual_region: str | None = None
    gtap_mode: bool = False  # the driver sets it when it runs
    base_calibrated: bool = False
    settled_seed: Any = None

    @classmethod
    def from_photo(cls, photo: Any) -> MPArrays:
        return cls(
            vars={
                n: VarArr(
                    list(c.keys),
                    c.value.copy(),
                    c.fixed.copy(),
                    c.lb.copy(),
                    c.ub.copy(),
                )
                for n, c in photo.vars.items()
            },
            rows={
                n: RowArr(list(r.keys), r.active.copy()) for n, r in photo.rows.items()
            },
        )

    @classmethod
    def build(
        cls,
        state: Any,
        backend: Any,
        cross: Any,
        *,
        params: Any,
        base_calibrated: bool = False,
    ) -> MPArrays:
        """The multiperiod state of ``build_block_model``, from the composed state.

        ``state`` is the ``StateModel`` of ``compose_block_state``, ``backend`` the
        single-period recording and ``cross`` the cross-period one. Reproduces the
        reflection (``GTAPBlockMultiPeriodModel.build_vars`` and
        ``build_equations_all_periods``) cell by cell:

        * every single-period Var in each period, at its level (1.0 when it has none),
          lb 0 only if Pyomo declares it ``NonNegativeReals``, no other bound; free
          except the ShockBlock / ``@overwrite`` instruments, fixed in every period;
        * every single-period row in each period, active; the Fisher auxiliaries and
          the ifSUB report rows are absent under ifSUB=1 (Pyomo drops them from the
          reflected SP; under ifSUB=0 they are present and active);
        * the rows of ``cross`` replace the single-period ones of the same name, and its
          ``mq_*`` Vars (free, at the value of the sum they define) are added;
          ``pwfact[base]`` is fixed at 1.

        Row cells come in recording order, not Pyomo's (sorted within a period)."""
        from equilibria.blocks.gtap import _derived_params as dp
        from equilibria.blocks.gtap.closure import FISHER_AUX_EQS, FISHER_AUX_VARS
        from equilibria.blocks.gtap.periods import PERIODS, SHOCK
        from equilibria.blocks.gtap.shock import SHOCK_INSTRUMENTS
        from equilibria.family.cross_period import mq_keys, refresh_aggregates
        from equilibria.templates.gtap.instruments import is_free_cell

        periods = list(PERIODS)
        n_t = len(periods)
        endo = dict(getattr(state, "_endogenous_instrument_cells", {}) or {})
        targets = dict(getattr(state, "_targets", {}) or {})
        instruments = {*SHOCK_INSTRUMENTS, *targets}

        vars_: dict[str, VarArr] = {}
        for name, doms in state.var_domains.items():
            if name in FISHER_AUX_VARS:
                continue
            keys = PeriodKeys([state.sets[d] for d in doms], periods)
            value = np.repeat(np.asarray(state.values[name], dtype=float).ravel(), n_t)
            value = np.where(np.isnan(value), 1.0, value)
            fixed = np.zeros(len(keys), dtype=bool)
            if name in instruments:
                libres = endo.get(name, frozenset())
                fixed[:] = True
                if libres:
                    for i, k in enumerate(keys):
                        if is_free_cell(k, libres):
                            fixed[i] = False
            lb = np.full(len(keys), 0.0 if name in state.nonneg_vars else -np.inf)
            vars_[name] = VarArr(keys, value, fixed, lb, np.full(len(keys), np.inf))

        # the @overwrite hooks' rows exist in the shock only, as Pyomo's
        # ``overwrite.shock_only`` deletes their other cells: no step can turn them on
        shock_rows = frozenset(getattr(state, "_shock_rows", ()) or ())
        rows: dict[str, RowArr] = {}
        for fam, recs in backend.records.items():
            if fam in FISHER_AUX_EQS or fam in cross.records:
                continue
            at = (SHOCK,) if fam in shock_rows else periods
            keys = RowKeys([tuple(idx) for idx, _ in recs], at)
            rows[fam] = RowArr(keys, np.ones(len(keys), dtype=bool))
        for fam, recs in cross.records.items():
            keys = [tuple(idx) for idx, _ in recs]
            rows[fam] = RowArr(keys, np.ones(len(keys), dtype=bool))

        # the cross recording reads these variables over (*their sets, periods): their
        # keys are that product in C order, so their dense positions are 0..n-1
        from equilibria.family.squared_system import seed_flat_index

        for name, cdoms in cross.var_domains.items():
            var, doms = vars_.get(name), state.var_domains.get(name)
            if (
                var is not None
                and doms is not None
                and tuple(cdoms[:-1]) == tuple(doms)
                and list(cross.sets[cdoms[-1]]) == periods
                and all(list(cross.sets[d]) == list(state.sets[d]) for d in doms)
            ):
                n = len(var.keys)
                seed_flat_index(var, tuple(cdoms), cross.sets, np.arange(n))

        for name, cells in mq_keys(list(state.sets["r"]), periods).items():
            n = len(cells)
            vars_[name] = VarArr(
                list(cells),
                np.zeros(n),
                np.zeros(n, dtype=bool),
                np.full(n, -np.inf),
                np.full(n, np.inf),
            )
        # ``build_equations_fisher`` anchors the world factor price index by fixing the
        # Var (a row would duplicate eq_pnum): ``pwfact[base] = 1``.
        pwfact = vars_.get("pwfact")
        if pwfact is not None and ("base",) in pwfact.keys:
            i = pwfact.pos(("base",))
            pwfact.value[i] = 1.0
            pwfact.fixed[i] = True

        mp = cls(
            vars_,
            rows,
            exogenous=frozenset(getattr(state, "_exogenous_instruments", ())),
            endogenous_instrument_cells=endo,
            targets=targets,
            shock_rows=shock_rows,
            fctts=dp.fctts_data(params, params.sets),
            residual_region=getattr(state, "_residual_region", None),
            base_calibrated=base_calibrated,
        )
        refresh_aggregates(cross, mp)
        return mp

    def copy(self) -> MPArrays:
        """Independent arrays; the (immutable) keys and their lookup caches are shared."""
        vars_ = {}
        for n, v in self.vars.items():
            # a table built later on either side is then seen by both (``periods``)
            v.__dict__.setdefault("_table", {})
            v.__dict__.setdefault("_columns", {})
            v.__dict__.setdefault("_grid", {})  # altertax.updated._grid_map
            c = copy.copy(v)
            c.value, c.fixed, c.lb, c.ub = (
                v.value.copy(),
                v.fixed.copy(),
                v.lb.copy(),
                v.ub.copy(),
            )
            vars_[n] = c
        rows = {}
        for n, r in self.rows.items():
            r.__dict__.setdefault("_table", {})
            r.__dict__.setdefault("_columns", {})
            c = copy.copy(r)
            c.active = r.active.copy()
            rows[n] = c
        return dataclasses.replace(self, vars=vars_, rows=rows)

    def var(self, name: str) -> VarArr:
        """The component, or ``KeyError``: a step must never skip a missing one."""
        try:
            return self.vars[name]
        except KeyError:
            raise KeyError(f"variable component {name!r} missing") from None

    def row(self, name: str) -> RowArr:
        try:
            return self.rows[name]
        except KeyError:
            raise KeyError(f"constraint component {name!r} missing") from None

    def name(self, var: str, i: int) -> str:
        return _name(var, self.vars[var].keys[i])

    def cells(self, var: str, period: str | None = None) -> np.ndarray:
        v = self.var(var)
        if period is None:
            return np.arange(len(v.keys))
        return np.flatnonzero(v.period == period)


class Squared:
    """Active rows and free columns in paired order (``row_names[k]`` <->
    ``col_names[k]``) and every cell of the active period.

    ``cells`` may be given as a callable that builds the dict on first access (the
    values it reads were captured when the system was squared).

    ``ids`` is a snapshot taken by ``square``: it is dropped when ``cells`` is assigned,
    but not when ``row_names`` / ``col_names`` are mutated in place. Do not mutate them
    after ``square``; ``SquaredSystem.build`` only guards against a length change (and
    rebuilds the ids from the names then)."""

    def __init__(
        self,
        row_names: Sequence[str],
        col_names: Sequence[str],
        cells: dict[str, tuple[float, bool, float, float]] | Callable[[], dict],
    ) -> None:
        self.row_names = row_names
        self.col_names = col_names
        self._cells = cells
        # integer ids of the rows / columns (``cell_index.SquaredIds``), set by
        # ``square``; ``SquaredSystem.build`` reads them instead of the name strings
        self.ids: Any = None

    @property
    def cells(self) -> dict[str, tuple[float, bool, float, float]]:
        if callable(self._cells):
            self._cells = self._cells()
        return cast("dict[str, tuple[float, bool, float, float]]", self._cells)

    @cells.setter
    def cells(self, value: dict) -> None:
        self._cells = value
        self.ids = None  # the ids describe the cells square captured

    def bounds(self) -> tuple[np.ndarray, np.ndarray]:
        """(lower, upper) of the columns, in order. Read off the arrays captured when
        the system was squared while nobody has asked for ``cells``: that dict has an
        entry per cell of the period and stays alive as long as the system."""
        if callable(self._cells) and self.ids is not None:
            got = self.ids.bounds()
            if got is not None:
                return got
        cells = self.cells
        return (
            np.array([cells[c][2] for c in self.col_names], dtype=float),
            np.array([cells[c][3] for c in self.col_names], dtype=float),
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Squared):
            return NotImplemented
        return (self.row_names, self.col_names, self.cells) == (
            other.row_names,
            other.col_names,
            other.cells,
        )

    __hash__ = None

    def __repr__(self) -> str:
        return f"Squared({len(self.row_names)} rows, {len(self.col_names)} cols)"


def squared_from_photo(b: Any) -> Squared:
    cells = {}
    for n, c in b.vars.items():
        for k, v, f, lo, up in zip(c.keys, c.value, c.fixed, c.lb, c.ub, strict=True):
            cells[_name(n, k)] = (float(v), bool(f), float(lo), float(up))
    return Squared(list(b.con_names), list(b.var_names), cells)


def _close(a: float, b: float) -> bool:
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    if np.isinf(a) or np.isinf(b):
        return a == b
    return abs(a - b) <= RTOL * max(1.0, abs(b))


def _few(items) -> str:
    items = sorted(items)
    return ", ".join(items[:5]) + (f" (+{len(items) - 5})" if len(items) > 5 else "")


def compare(
    got: Squared,
    want: Squared,
    incidence: dict[str, set[str]],
    hard: set[tuple[str, str]],
) -> list[str]:
    """Differences between ``got`` and the reference ``want`` (empty = parity).

    A pairing is valid when it is a bijection, keeps every ``hard`` GAMS pair
    (locked; may lie outside the row's incidence) and pairs no fewer rows inside
    their incidence than the reference: the rest are leftover columns, as in
    Pyomo's ``structural_matching``."""
    msgs = []
    gr, wr = set(got.row_names), set(want.row_names)
    if gr != wr:
        msgs.append(f"rows: missing {_few(wr - gr)}; extra {_few(gr - wr)}")
    gc, wc = set(got.col_names), set(want.col_names)
    if gc != wc:
        msgs.append(f"cols: missing {_few(wc - gc)}; extra {_few(gc - wc)}")

    if got.cells.keys() != want.cells.keys():
        msgs.append(
            f"cells: missing {_few(want.cells.keys() - got.cells.keys())}; "
            f"extra {_few(got.cells.keys() - want.cells.keys())}"
        )
    bad: dict[str, list[str]] = {"value": [], "fixed": [], "lb": [], "ub": []}
    for name in got.cells.keys() & want.cells.keys():
        (gv, gf, gl, gu), (wv, wf, wl, wu) = got.cells[name], want.cells[name]
        if gf != wf:
            bad["fixed"].append(name)
        if not _close(gv, wv):
            bad["value"].append(name)
        if not _close(gl, wl):
            bad["lb"].append(name)
        if not _close(gu, wu):
            bad["ub"].append(name)
    msgs += [f"{what}: {_few(names)}" for what, names in bad.items() if names]

    if len(got.row_names) != len(got.col_names):
        msgs.append(f"pairing: {len(got.row_names)} rows vs {len(got.col_names)} cols")
    else:
        if len(set(got.col_names)) != len(got.col_names):
            msgs.append("pairing: a column is paired twice")
        pairs = set(zip(got.row_names, got.col_names, strict=True))
        lost = [f"{r}<->{c}" for r, c in hard - pairs if r in gr]
        if lost:
            msgs.append(f"hard pairs not kept: {_few(lost)}")

        def inside(names: Squared) -> int:
            return sum(
                1
                for r, c in zip(names.row_names, names.col_names, strict=True)
                if c in incidence.get(r, ()) or (r, c) in hard
            )

        n_got, n_want = inside(got), inside(want)
        if n_got < n_want:
            msgs.append(
                f"pairing: {n_got} rows paired inside their incidence, "
                f"the reference pairs {n_want}"
            )
    return msgs
