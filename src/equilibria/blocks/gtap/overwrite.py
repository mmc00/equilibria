"""``@overwrite``: modify a GTAP block from the notebook of an exercise.

A notebook is an exercise. Its hooks are registered on the block's CLASS and last
the whole process, so everything that builds blocks sees them: ``build_block_model``,
the single-period reference model (``sp_reference.build_sp_reference``) and the
calibration.
The hook runs after the original ``setup`` of the block and gets a ``BlockEdit``::

    @overwrite(ShockBlock, period="shock")
    def unemployment(b):
        b.endogenous("aft", ("USA", "LABOR"))

    @overwrite(ClosureBlock, period="shock")
    def real_wage(b):
        b.equation("eq_wreal", ("USA", "LABOR"),
                   lambda m, r, f: m.pft[r, f] == value(m.pft[r, f]) * ppriv_tornqvist(m, r))

The closure changes ONLY in the shock, like the GEMPACK ``swap`` and the GAMS one
(compStat): base and check follow the standard closure (the cell fixed, without the
new row), so the check still replicates the benchmark. ``period`` only accepts
``"shock"``.

A quantity target (TBL94: output -1%; ME9A: real GDP) is declared with
``b.target``: a new Var, registered as an instrument and fixed at 1, and the row
``quantity[shock] = target[shock] x quantity[check]``. The shock enters as a % with
``shocks.apply_shock`` (a target is "pct": -1 is the factor 0.99)::

    @overwrite(ShockBlock, period="shock")
    def regulation(b):
        b.endogenous("prdtx_rai", ("USA", "MFG", "MFG"))
        b.target("qca_target", ("USA", "MFG", "MFG"),
                 quantity=lambda m, r, a, i: m.x[r, a, i], domains=("r", "a", "i"))

The rule of ``equation`` (and ``quantity``) is written over the ONE-period model
(without ``t``). When it is built, the Vars have their base levels (cal.gms), so
``value(...)`` inside an ``equation`` rule is a BASE constant; to anchor to the
check (which in ME9 does not reproduce the base) use ``b.target``.

Hooks last for the whole process, so the hooks of one exercise would change the next
exercise built in the same process (#214). ``build_block_model`` warns
(``StaleOverwriteWarning``) when hooks registered before the previous build are still
active; call ``overwrite.clear()`` before registering a new exercise's hooks.

Spec: dev-tools/equilibria-tools/plans/superpowers/specs/2026-10-01-overwrite-bloques-design.md
"""

from __future__ import annotations

import contextlib
import warnings
from collections.abc import Callable, Generator, Iterator, Mapping
from typing import Any, NamedTuple

from equilibria.blocks.base import Block
from equilibria.blocks.gtap.periods import CHECK, SHOCK, as_key
from equilibria.core.symbolic_equations import SymbolicEquation

Hook = Callable[["BlockEdit"], None]

# block class -> {function name: hook}, in registration order.
_HOOKS: dict[type, dict[str, Hook]] = {}

# (block class, hook name) -> number of top-level builds done when it was registered.
# A hook stamped before the last build belongs to an earlier exercise or is reused
# on purpose; building() warns about it (#214).
_STAMPS: dict[tuple[type, str], int] = {}
# (block class, hook name) of the hooks a named closure registered (``scoped(keyed=True)``):
# they come from the closure's own fields, which every cache key covers, so they do not
# turn the caches off (MAR-362). A notebook's hooks are in no key and do.
_KEYED: set[tuple[type, str]] = set()
_BUILDS = 0
_DEPTH = 0


class StaleOverwriteWarning(UserWarning):
    """A model is built with ``@overwrite`` hooks left from a previous build (#214)."""


# Order in which the set of each label of a cell is searched (``equation``).
_SET_ORDER = ("r", "f", "a", "i", "aa", "rp")


class Target(NamedTuple):
    """A ``b.target`` target: its domains and its ``(cell, quantity)`` cells."""

    domains: tuple[str, ...]
    cells: list[tuple[tuple, Callable[..., Any]]]


def _merge_target(
    store: dict[str, Target],
    name: str,
    domains: tuple[str, ...],
    cells: list[tuple[tuple, Callable[..., Any]]],
) -> None:
    """Add ``cells`` to target ``name`` of ``store``; fail if the domains change."""
    known = store.setdefault(name, Target(domains, []))
    if known.domains != domains:
        raise ValueError(f"target {name!r}: domains {domains} != {known.domains}")
    known.cells.extend(cells)


def target_row(name: str) -> str:
    """The name of the row of a ``b.target`` target."""
    return f"eq_{name}"


class _Row(NamedTuple):
    """A family of ``b.equation`` rows: its domains and ``{cell: rule}``."""

    domains: tuple[str, ...]
    rules: dict[tuple, Callable[..., Any]]

    def symbolic(self, name: str) -> SymbolicEquation:
        rules = self.rules

        class _Eq(SymbolicEquation):
            def build_expression(self, pyomo_model, indices):
                rule = rules.get(tuple(indices))
                if rule is None:
                    return None
                try:
                    return rule(pyomo_model, *indices)
                except AttributeError as e:
                    if "is_potentially_variable" not in str(e):
                        raise
                    raise TypeError(
                        f"{name}{tuple(indices)}: the rule calls a Pyomo function "
                        "(exp, log, sqrt) on the family recorder; use "
                        "equilibria.blocks.gtap.overwrite.exp, overwrite.log or "
                        "overwrite.sqrt, which work on both backends"
                    ) from e

        return _Eq(name=name, domains=self.domains)


class _Overwrite:
    """The decorator, plus ``clear``/``registered``/``active`` (tests and the cache)."""

    def __call__(self, cls: type, period: str = SHOCK) -> Callable[[Hook], Hook]:
        if period != SHOCK:
            raise ValueError(
                f"@overwrite: period={period!r}; the closure only changes in the "
                f"{SHOCK!r} (base and check follow the standard one)"
            )

        def deco(fn: Hook) -> Hook:
            # Key = function name: re-running the notebook cell replaces the hook
            # instead of stacking it.
            name = getattr(fn, "__name__", repr(fn))
            _HOOKS.setdefault(cls, {})[name] = fn
            _STAMPS[(cls, name)] = _BUILDS
            _KEYED.discard((cls, name))
            return fn

        return deco

    def clear(self) -> None:
        _HOOKS.clear()
        _STAMPS.clear()
        _KEYED.clear()

    @contextlib.contextmanager
    def building(self) -> Generator[None]:
        """Mark one top-level model build (``build_block_model``).

        Re-entrant: the builds made inside it (the settle of ``base_calibrated``,
        the capFlex risk build) are part of the same one. On the outermost entry it
        warns if any hook was registered before the previous build.
        """
        global _BUILDS, _DEPTH
        if _DEPTH == 0:
            stale = sorted(
                f"{cls.__name__}.{name}"
                for (cls, name), stamp in _STAMPS.items()
                if stamp < _BUILDS
            )
            if stale:
                warnings.warn(
                    "@overwrite hooks registered before the previous model build are "
                    f"still active: {', '.join(stale)}. If they belong to an earlier "
                    "exercise, call overwrite.clear() before registering this one's "
                    "hooks (#214).",
                    StaleOverwriteWarning,
                    stacklevel=4,
                )
            _BUILDS += 1
        _DEPTH += 1
        try:
            yield
        finally:
            _DEPTH -= 1

    @contextlib.contextmanager
    def scoped(
        self, hooks: Mapping[type, Mapping[str, Hook]], *, keyed: bool = False
    ) -> Generator[None]:
        """Register ``hooks`` ({block class: {name: hook}}) for the ``with`` body only.

        On the way out (also on an exception) exactly those names are removed and any
        hook of the same class and name they replaced comes back; every other hook
        stays. A named closure (``ClosureConfig.unemp``) uses it so its hooks never
        leak into the next exercise, with ``keyed=True``: its hooks are made from the
        closure's fields, which every cache key covers, so they leave the caches on
        (``unkeyed_active``)."""
        saved = {
            (cls, name): (
                _HOOKS.get(cls, {}).get(name),
                _STAMPS.get((cls, name)),
                (cls, name) in _KEYED,
            )
            for cls, named in hooks.items()
            for name in named
        }
        for cls, named in hooks.items():
            for name, fn in named.items():
                _HOOKS.setdefault(cls, {})[name] = fn
                _STAMPS[(cls, name)] = _BUILDS
                if keyed:
                    _KEYED.add((cls, name))
                else:
                    _KEYED.discard((cls, name))
        try:
            yield
        finally:
            for (cls, name), (fn, stamp, was_keyed) in saved.items():
                _KEYED.discard((cls, name))
                if was_keyed:
                    _KEYED.add((cls, name))
                if fn is None:
                    _HOOKS.get(cls, {}).pop(name, None)
                    _STAMPS.pop((cls, name), None)
                    if cls in _HOOKS and not _HOOKS[cls]:
                        del _HOOKS[cls]
                else:
                    _HOOKS[cls][name] = fn
                    _STAMPS[(cls, name)] = stamp if stamp is not None else _BUILDS

    def registered(self, cls: type) -> list[str]:
        return list(_HOOKS.get(cls, {}))

    def active(self) -> bool:
        return any(_HOOKS.values())

    def unkeyed_active(self) -> bool:
        """A hook no cache key covers is registered (any but a named closure's): the
        caches must be skipped."""
        return any(
            (cls, name) not in _KEYED for cls, named in _HOOKS.items() for name in named
        )


overwrite = _Overwrite()


def require_blocks(where: str) -> None:
    """Fail if there are active hooks: ``where`` builds the model WITHOUT blocks (the
    monolith), so it would ignore them silently."""
    if overwrite.active():
        raise RuntimeError(
            f"{where}: there are active @overwrite hooks and the monolith does not "
            "apply them; use the blocks path (without "
            "EQUILIBRIA_GTAP_REF_MODEL=monolith)"
        )


class BlockEdit:
    """What a hook can change in a block already built by its ``setup``."""

    def __init__(self, set_manager: Any, variables: dict, equations: list) -> None:
        self.set_manager = set_manager
        self.variables = variables
        self.equations = equations
        self._endogenous: dict[str, set[tuple]] = {}
        self._targets: dict[str, Target] = {}
        self._rows: dict[str, _Row] = {}

    def endogenous(self, name: str, cell: tuple) -> None:
        """Cell ``cell`` of instrument ``name`` stops being exogenous, only in the
        shock: in base and check it stays fixed at its benchmark."""
        from equilibria.blocks.gtap.shock import SHOCK_INSTRUMENTS

        if name not in SHOCK_INSTRUMENTS:
            raise ValueError(
                f"{name!r} is not a ShockBlock instrument; instruments: "
                f"{sorted(SHOCK_INSTRUMENTS)}"
            )
        self._endogenous.setdefault(name, set()).add(tuple(cell))

    def equation(
        self,
        name: str,
        cell: tuple,
        rule: Callable[..., Any],
        domains: tuple[str, ...] | None = None,
    ) -> None:
        """Add row ``name`` over cell ``cell``: ``rule(m, *cell)``, only in the
        shock. Calling it again with the same name adds another cell to the family."""
        cell = tuple(cell)
        doms = tuple(domains) if domains is not None else self._domains(cell)
        row = self._rows.setdefault(name, _Row(doms, {}))
        if row.domains != doms:
            raise ValueError(f"equation {name!r}: domains {doms} != {row.domains}")
        if cell in row.rules:
            raise ValueError(f"equation {name!r}: cell {cell} already has a row")
        row.rules[cell] = rule

    def target(
        self,
        name: str,
        cell: tuple,
        quantity: Callable[..., Any],
        domains: tuple[str, ...] | None = None,
    ) -> None:
        """Declare target ``name`` over ``quantity(m, *cell)``.

        ``name`` is a new Var, registered as an instrument and fixed at 1 in the 3
        periods (it is added after all the blocks, ``add_targets``). The row
        ``eq_<name>`` lives only in the shock: ``quantity[shock] = name[shock] x
        quantity[check]`` (``shock_only``), like the GEMPACK ``swap``. In the
        one-period model (no check) it anchors to the base WITHOUT scaling: the
        constant is read when the row is built, before ``apply_production_scaling``;
        the multiperiod model rewrites it."""
        from pyomo.environ import value

        cell = tuple(cell)
        doms = tuple(domains) if domains is not None else self._domains(cell)
        _merge_target(self._targets, name, doms, [(cell, quantity)])
        self.equation(
            target_row(name),
            cell,
            lambda m, *c: (
                quantity(m, *c) == getattr(m, name)[c] * float(value(quantity(m, *c)))
            ),
            domains=doms,
        )

    def endogenized(self) -> dict[str, set[tuple]]:
        """The cells ``endogenous`` freed, by instrument."""
        return {k: set(v) for k, v in self._endogenous.items()}

    def declared_targets(self) -> dict[str, Target]:
        """The targets ``target`` declared."""
        return {k: Target(t.domains, list(t.cells)) for k, t in self._targets.items()}

    def row_names(self) -> set[str]:
        """The names of the rows ``equation`` and ``target`` added."""
        return set(self._rows)

    def row_equations(self) -> list[SymbolicEquation]:
        """The rows of ``equation`` and ``target``, one family per name."""
        return [row.symbolic(name) for name, row in self._rows.items()]

    def _domains(self, cell: tuple) -> tuple[str, ...]:
        doms = []
        for label in cell:
            for s in _SET_ORDER:
                if s in self.set_manager and label in list(self.set_manager.get(s)):
                    doms.append(s)
                    break
            else:
                raise ValueError(
                    f"label {label!r} is not in any set {_SET_ORDER}; "
                    "pass domains= explicitly"
                )
        return tuple(doms)


class _HookedBlock(Block):
    """Wrap a block and apply the hooks of its class after ``setup``."""

    inner: Any = None
    hooks: list[Any] = []
    endogenous: dict[str, set[tuple]] = {}
    targets: dict[str, Target] = {}
    rows: set[str] = set()

    def setup(self, set_manager, parameters, variables) -> list[SymbolicEquation]:
        equations = list(self.inner.setup(set_manager, parameters, variables))
        edit = BlockEdit(set_manager, variables, equations)
        for fn in self.hooks:
            fn(edit)
        for name, cells in edit.endogenized().items():
            self.endogenous.setdefault(name, set()).update(cells)
        for name, t in edit.declared_targets().items():
            _merge_target(self.targets, name, t.domains, t.cells)
        self.rows.update(edit.row_names())
        return [*edit.equations, *edit.row_equations()]


def with_overwrites(block: Any) -> Any:
    """The block as is if its class has no hooks; otherwise, wrapped."""
    hooks = list(_HOOKS.get(type(block), {}).values())
    if not hooks:
        return block
    return _HookedBlock(
        name=block.name,
        description=block.description,
        required_sets=list(block.required_sets),
        inner=block,
        hooks=hooks,
        endogenous={},
        targets={},
        rows=set(),
    )


def endogenous_cells(blocks: list[Any]) -> dict[str, frozenset[tuple]]:
    """The instrument cells the hooks made endogenous."""
    out: dict[str, set[tuple]] = {}
    for b in blocks:
        for name, cells in getattr(b, "endogenous", {}).items():
            out.setdefault(name, set()).update(cells)
    return {k: frozenset(v) for k, v in out.items()}


def shock_rows(blocks: list[Any]) -> frozenset[str]:
    """The names of the rows the hooks added (they apply only in the shock)."""
    return frozenset(n for b in blocks for n in getattr(b, "rows", ()))


def collect_targets(blocks: list[Any]) -> dict[str, Target]:
    """The targets the hooks of all the blocks declared."""
    out: dict[str, Target] = {}
    for b in blocks:
        for name, t in getattr(b, "targets", {}).items():
            _merge_target(out, name, t.domains, t.cells)
    return out


def add_targets(model: Any, targets: dict[str, Target]) -> None:
    """Add the Var of each target, at 1, to the built ``equilibria.model.Model``.

    It goes after all the blocks and does not go through ``add_block`` (which
    accepts a shared name if the declaration is identical: ``ev``/``cv``/``pwfact``),
    so a target with a name already used has to fail here.
    """
    from equilibria.blocks.gtap import _derived_params as dp
    from equilibria.core.variables import Variable

    for name, t in targets.items():
        if name in model.variable_manager:
            raise ValueError(
                f"target {name!r}: there is already a variable with that name"
            )
        elems = [list(model.set_manager.get(d)) for d in t.domains]
        model.add_variable(
            Variable(
                name=name,
                value=dp.to_array({}, elems, 1.0),
                domains=t.domains,
                domain="Reals",
                lower=float("-inf"),
                upper=float("inf"),
            )
        )


class _PeriodIndex:
    """``var[k]`` of one period: ``var[(*k, t)]`` of the multiperiod model."""

    def __init__(self, var: Any, period: str) -> None:
        self._var = var
        self._t = period

    def __getitem__(self, k: Any) -> Any:
        return self._var[(*as_key(k), self._t)]


class _AtPeriod:
    """View of ONE period of the multiperiod model: ``v[k]`` is ``v[(*k, t)]``.

    It lets a rule written for the one-period model (``quantity`` of
    ``b.target``) be evaluated on the Vars of any period. A scalar Var of the
    one-period model is indexed only by the period: its cell is returned. It only
    translates Vars: any other indexed component (a per-period Param or
    Expression) fails, instead of being read without the period."""

    def __init__(self, m: Any, period: str) -> None:
        self._m = m
        self._t = period

    def __getattr__(self, name: str) -> Any:
        from pyomo.environ import Var

        comp = getattr(self._m, name)
        if getattr(comp, "ctype", None) is Var:
            if comp.dim() == 1:
                return comp[self._t]
            return _PeriodIndex(comp, self._t)
        if callable(getattr(comp, "is_indexed", None)) and comp.is_indexed():
            raise ValueError(
                f"b.target: the quantity rule reads {name!r}, which is indexed and is "
                "not a Var; only Vars can be read (they are translated to the period)"
            )
        return comp


def shock_only(m: Any) -> None:
    """Leave the hook rows only in the shock and anchor the ``b.target`` rows to the
    check: ``quantity[shock] = target[shock] x quantity[check]``.

    It runs after mirroring the rows of the one-period model (in all the periods
    or in one, ``build_equations_intra``); it is idempotent."""
    rows = getattr(m, "_shock_rows", None) or frozenset()
    for name in rows:
        con = getattr(m, name, None)
        if con is None:
            continue
        for idx in [i for i in con if i[-1] != SHOCK]:
            del con[idx]
    targets: dict[str, Target] = getattr(m, "_targets", None) or {}
    shock, check = _AtPeriod(m, SHOCK), _AtPeriod(m, CHECK)
    for name, t in targets.items():
        con = getattr(m, target_row(name), None)
        if con is None:
            continue
        for cell, quantity in t.cells:
            idx = (*cell, SHOCK)
            if idx in con:
                con[idx].set_value(
                    quantity(shock, *cell)
                    == getattr(m, name)[idx] * quantity(check, *cell)
                )


def _is_node(x: Any) -> bool:
    """A node of the family recorder (``equilibria.family.recorder.Node``), checked
    without importing family (blocks must not load it)."""
    return (
        type(x).__name__ == "Node"
        and type(x).__module__ == "equilibria.family.recorder"
    )


def exp(x: Any) -> Any:
    """``exp`` for a hook rule on either backend: the family recorder's on a recorder
    node, Pyomo's otherwise (Pyomo's rejects recorder nodes)."""
    if _is_node(x):
        from equilibria.family.recorder import intrinsic

        return intrinsic("exp")(x)
    from pyomo.environ import exp as pyomo_exp

    return pyomo_exp(x)


def log(x: Any) -> Any:
    """``log`` for a hook rule on either backend (see ``exp``)."""
    if _is_node(x):
        from equilibria.family.recorder import intrinsic

        return intrinsic("log")(x)
    from pyomo.environ import log as pyomo_log

    return pyomo_log(x)


def sqrt(x: Any) -> Any:
    """``sqrt`` for a hook rule on either backend (see ``exp``)."""
    if _is_node(x):
        from equilibria.family.recorder import intrinsic

        return intrinsic("sqrt")(x)
    from pyomo.environ import sqrt as pyomo_sqrt

    return pyomo_sqrt(x)


def ppriv_tornqvist(m: Any, r: str) -> Any:
    """Tornqvist index of household consumption of ``r`` against the base.

    ``ln T = sum_i 1/2 (s_i,0 + s_i) ln(pa_i / pa_i,0)``, with
    ``s_i = pa*xaa(hhd) / sum pa*xaa(hhd)``. It is GEMPACK's ``ppriv`` (a Divisia)
    in one step: in TBL65A, the Divisia over the GAMS path gives +9.2576, the
    Tornqvist +9.2574 and ``ppriv`` +9.2580. The base constants are read when the
    row is built, when the Vars have their base levels.
    """
    from pyomo.environ import value

    hh = [i for i in m.i if float(value(m.xaa[r, i, "hhd"])) > 0.0]
    pa0 = {i: float(value(m.pa[r, i, "hhd"])) for i in hh}
    e0 = {i: pa0[i] * float(value(m.xaa[r, i, "hhd"])) for i in hh}
    tot0 = sum(e0.values())
    gasto = sum(m.pa[r, i, "hhd"] * m.xaa[r, i, "hhd"] for i in hh)
    return exp(
        sum(
            0.5
            * (e0[i] / tot0 + m.pa[r, i, "hhd"] * m.xaa[r, i, "hhd"] / gasto)
            * log(m.pa[r, i, "hhd"] / pa0[i])
            for i in hh
        )
    )
