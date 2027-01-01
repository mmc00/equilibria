"""Numbers that remember their name, and the model that gives them to a block.

A block's ``build_expression`` reads parameters as plain numbers and drops or picks terms
with ``if``. :class:`Named` is such a number, so the same code runs unchanged, and it also
keeps the formula it comes from. It is used only to describe: no solve sees it.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from typing import Any

import numpy as np

from equilibria.equations.tree import BINARY, UNARY, Const, Formula, Index, Op, Ref
from equilibria.equations.tree import Tree as _Tree

_INTRINSICS = ("sqrt", "log", "exp")


class Named:
    """A number and the formula it comes from."""

    __slots__ = ("is_variable", "tree", "value")

    def __init__(self, tree: _Tree, value: float, is_variable: bool = False) -> None:
        self.tree, self.value, self.is_variable = tree, float(value), is_variable

    __hash__ = object.__hash__

    def __repr__(self) -> str:
        return f"Named({self.tree!r}, {self.value!r})"

    # --- as a number ---
    def __float__(self) -> float:
        return self.value

    def __bool__(self) -> bool:
        return self.value != 0.0

    def __lt__(self, other: Any) -> bool:
        return self.value < float(other)

    def __le__(self, other: Any) -> bool:
        return self.value <= float(other)

    def __gt__(self, other: Any) -> bool:
        return self.value > float(other)

    def __ge__(self, other: Any) -> bool:
        return self.value >= float(other)

    def __eq__(self, other: Any) -> Any:
        """A comparison of numbers, or the equation when a variable takes part."""
        if not isinstance(other, (Named, int, float, np.number)):
            return NotImplemented
        right = _named(other)
        if self.is_variable or right.is_variable:
            return Formula(self.tree, right.tree)
        return self.value == right.value

    # --- what pyomo.environ.value asks, so that it gives this object back ---
    def __call__(self, exception: bool = True) -> Named:
        return self

    def is_numeric_type(self) -> bool:
        return True

    def is_expression_type(self, *_args: Any) -> bool:
        return False

    def is_constant(self) -> bool:
        return False

    def is_fixed(self) -> bool:
        return not self.is_variable

    def is_potentially_variable(self) -> bool:
        return self.is_variable

    def is_indexed(self) -> bool:
        return False

    # --- arithmetic ---
    def __add__(self, other: Any) -> Named:
        return _binary("add", self, other)

    def __radd__(self, other: Any) -> Named:
        return _binary("add", other, self)

    def __sub__(self, other: Any) -> Named:
        return _binary("sub", self, other)

    def __rsub__(self, other: Any) -> Named:
        return _binary("sub", other, self)

    def __mul__(self, other: Any) -> Named:
        return _binary("mul", self, other)

    def __rmul__(self, other: Any) -> Named:
        return _binary("mul", other, self)

    def __truediv__(self, other: Any) -> Named:
        return _binary("div", self, other)

    def __rtruediv__(self, other: Any) -> Named:
        return _binary("div", other, self)

    def __pow__(self, other: Any) -> Named:
        return _binary("pow", self, other)

    def __rpow__(self, other: Any) -> Named:
        return _binary("pow", other, self)

    def __neg__(self) -> Named:
        return _unary("neg", self)

    def __abs__(self) -> Named:
        return _unary("abs", self)


def _named(x: Any) -> Named:
    return x if isinstance(x, Named) else Named(Const(float(x)), x)


def _binary(kind: str, left: Any, right: Any) -> Named:
    a, b = _named(left), _named(right)
    ta, tb = a.tree, b.tree
    zero, one = Const(0.0), Const(1.0)
    # only a plain number disappears: a share that is 1 in this data keeps its name
    if kind == "add" and ta == zero:
        return b
    if kind in ("add", "sub") and tb == zero:
        return a
    if kind == "add" and isinstance(tb, Op) and tb.kind == "neg":
        return _binary("sub", a, Named(tb.args[0], -b.value, b.is_variable))
    if kind == "mul" and zero in (ta, tb):
        return Named(zero, 0.0)
    if kind == "mul" and ta == one:
        return b
    if kind in ("mul", "div", "pow") and tb == one:
        return a
    value = BINARY[kind](a.value, b.value)
    if isinstance(ta, Const) and isinstance(tb, Const):
        return Named(Const(value), value)
    return Named(Op(kind, (ta, tb)), value, a.is_variable or b.is_variable)


def _unary(kind: str, x: Named) -> Named:
    return Named(Op(kind, (x.tree,)), UNARY[kind](x.value), x.is_variable)


class NamedDict(dict):
    """A dictionary of numbers (``elasticities.sigmap``) that gives them with their name."""

    def __init__(self, name: str, domains: tuple[str, ...], data: Mapping) -> None:
        super().__init__(data)
        self.name, self.domains = name, domains

    def _cell(self, key: Any, value: Any) -> Named:
        labels = key if isinstance(key, tuple) else (key,)
        return Named(Ref(self.name, _index(self.domains, labels)), value)

    def __getitem__(self, key: Any) -> Named:
        return self._cell(key, super().__getitem__(key))

    def get(self, key: Any, default: Any = None) -> Any:
        value = super().get(key, default)
        return None if value is None else self._cell(key, value)


def _index(domains: tuple[str, ...], labels: tuple[str, ...]) -> tuple[Index, ...]:
    return tuple(Index(d, str(e)) for d, e in zip(domains, labels, strict=True))


class _View:
    """``m.nd``: gives ``m.nd[r, a]`` with its name."""

    def __init__(
        self,
        name: str,
        domains: tuple[str, ...],
        values: np.ndarray,
        sets: Mapping[str, list[str]],
        is_variable: bool,
    ) -> None:
        self.name, self.domains, self.is_variable = name, domains, is_variable
        self.position = [{e: n for n, e in enumerate(sets[d])} for d in domains]
        self.values = np.asarray(values, float).reshape([len(p) for p in self.position])

    def __getitem__(self, key: Any) -> Named:
        labels = key if isinstance(key, tuple) else (key,)
        at = tuple(p[e] for p, e in zip(self.position, labels, strict=True))
        tree = Ref(self.name, _index(self.domains, labels))
        return Named(tree, self.values[at], self.is_variable)


class DescribingModel:
    """What a block sees as its model while it is described.

    ``params`` and ``variables`` map a name to ``(domains, values)``; ``levels`` replaces
    the values of some variables."""

    def __init__(
        self,
        sets: Mapping[str, list[str]],
        params: Mapping[str, tuple[tuple[str, ...], np.ndarray]],
        variables: Mapping[str, tuple[tuple[str, ...], np.ndarray]],
        levels: Mapping[str, np.ndarray] | None = None,
    ) -> None:
        self._sets = {k: list(v) for k, v in sets.items()}
        self._names: dict[str, Any] = {}
        for source, is_variable in ((params, False), (variables, True)):
            for name, (domains, values) in source.items():
                if is_variable and levels is not None and name in levels:
                    values = levels[name]
                if domains:
                    view: Any = _View(
                        name, tuple(domains), values, self._sets, is_variable
                    )
                else:
                    scalar = float(np.ravel(values)[0])
                    view = Named(Ref(name, ()), scalar, is_variable)
                self._names[name] = view

    @classmethod
    def from_model(
        cls, model: Any, levels: Mapping[str, np.ndarray] | None = None
    ) -> DescribingModel:
        """The same names as an equilibria ``Model``."""
        sm, pm, vm = (
            model.set_manager,
            model.parameter_manager,
            model.variable_manager,
        )
        return cls(
            {n: list(sm.get(n).iter_elements()) for n in sm.list_sets()},
            {n: (tuple(p.domains), p.value) for n in pm.list_params() for p in [pm.get(n)]},
            {n: (tuple(v.domains), v.value) for n in vm.list_vars() for v in [vm.get(n)]},
            levels,
        )  # fmt: skip

    def __getattr__(self, name: str) -> Any:
        own = self.__dict__
        if name in own.get("_sets", {}):
            return own["_sets"][name]
        if name in own.get("_names", {}):
            return own["_names"][name]
        raise AttributeError(name)


def _named_intrinsic(name: str) -> Callable[[Any], Any]:
    def call(x: Any) -> Any:
        return _unary(name, _named(x))

    return call


@contextmanager
def named_intrinsics(
    make: Callable[[str], Callable[[Any], Any]] = _named_intrinsic,
) -> Generator[None]:
    """While it is open, Pyomo's ``log``, ``exp`` and ``sqrt`` are those of ``make``, in
    ``pyomo.environ`` and in every equilibria module that imported them."""
    import pyomo.environ as pe

    originals = {n: getattr(pe, n) for n in _INTRINSICS}
    modules = [pe] + [
        m
        for n, m in list(sys.modules.items())
        if m is not None and n.partition(".")[0] == "equilibria"
    ]
    places = [
        (m, n)
        for m in modules
        for n in _INTRINSICS
        if getattr(m, n, None) is originals[n]
    ]
    try:
        for m, n in places:
            setattr(m, n, make(n))
        yield
    finally:
        for m, n in places:
            setattr(m, n, originals[n])


def _keep(x: Any = 0.0) -> Any:
    """``float`` for a rule that is described: a named number stays as it is."""
    return x if isinstance(x, Named) else float(x)


@contextmanager
def named_floats(package: str = "equilibria.blocks") -> Generator[None]:
    """While it is open, ``float(x)`` in the modules of ``package`` keeps the name of ``x``.

    A rule that says ``float(value(m.etaf[r, f]))`` would give a plain number."""
    places = [
        m
        for n, m in list(sys.modules.items())
        if m is not None and (n == package or n.startswith(package + "."))
    ]
    places = [m for m in places if "float" not in vars(m)]
    try:
        for m in places:
            vars(m)["float"] = _keep
        yield
    finally:
        for m in places:
            del vars(m)["float"]
