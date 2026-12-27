"""Mapping: what corresponds to what in two solutions, as the user declares it.

The module guesses nothing: the names of the variables on each side, the order of their
dimensions, the renaming of elements and periods, the tolerance of each variable and the
thresholds of the summary come from the map. What is missing is an error when it loads, not a
hidden default.

Form (YAML or dict)::

    periods:                 # optional; renames periods per side -> common name
      b: {pre: check, post: shock}
    sets:                    # optional; renames elements PER SET and side
      ACT: {a: {a_Food: Food}}
      COMM: {a: {strip_prefix: [c_]}}   # a rule: removes the prefix (c_Food -> Food)
    variables:
      - name: output         # common name in the report
        a: {var: xp, dims: [REG, ACT]}
        b: {var: qo, dims: [ACT, REG]}
        tol: {rel: 0.001, abs_floor: 1.0e-6}
      - name: output_level   # quantities: undo the scales of one side
        a:
          var: xp
          dims: [REG, ACT]
          divide_by:         # compared level = level / product of the scales
            - {param: xscale, dims: [REG, ACT]}   # a parameter of THAT source
            - {value: 1.0e-6, why: "inScale: the source does not store it"}
        b: {var: qo, dims: [ACT, REG]}
        tol: {rel: 0.001, abs_floor: 1.0e-6}
    exclude:
      - {var: ppriv, why: "Divisia index: it has no form in levels"}
      - var: factor_price    # only some cells of a variable of the map
        where: {FP: [NatRes], period: [shock]}
        why: "GAMS defines pft only for mobile factors"
    thresholds: [0.001, 0.005, 0.01]

Each entry of ``dims`` names the set of that dimension (without the period). A and B must have
the same ones, in the order each source has; the common order of the report is that of A. If a
variable repeats a set (e.g. origin and destination), each dimension needs its own label and its
own renaming. An element or period with no renaming keeps its name. ``strip_prefix`` (a list of
prefixes, per set and side) is a rule for the prefixes that GAMS uses to tell sets apart (``a_``,
``c_``): it removes the first one that matches; an explicit renaming of the same element wins.

``divide_by`` undoes the scales with which a source stores its levels (GAMS and equilibria
multiply the GTAP quantities by ``inScale`` and ``xscale[r,a]``). A ``param`` is read from the
same source (``params=`` when it is created; ``Mapping.params(side)`` lists them) and its
``dims`` are dims of the variable; a missing parameter or cell is an error. A constant
(``value``) needs its ``why``.

An exclusion without ``where`` takes out a whole variable (which cannot be in ``variables``).
With ``where`` it takes out only some cells of a variable OF THE MAP (``var`` is its ``name``):
each key is one of its ``dims`` (or ``period``) and its value the list of elements (or periods)
with the common names, already renamed. A cell is excluded if it meets every key. It is for the
cells that one side does not define (GAMS leaves out of the GDX what its model does not have, as
it does with zeros). ``why`` is always required.
"""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from equilibria.compare.errors import MappingError
from equilibria.compare.solution import Index

SIDES = ("a", "b")


@dataclass(frozen=True)
class Tolerance:
    """``d = |A-B| / max(|ref|, abs_floor)``; the cell passes if ``d <= rel``."""

    rel: float
    abs_floor: float


@dataclass(frozen=True)
class Scale:
    """A scale undone on one side: the compared level is level / scale.

    ``param`` + ``dims``: a parameter of the SAME source, indexed by those dims of the variable
    (in that order). ``value`` + ``why``: a constant that the source does not store (e.g.
    ``inScale``), always with the reason.
    """

    param: str | None = None
    dims: tuple[str, ...] = ()
    value: float | None = None
    why: str = ""

    def describe(self) -> str:
        if self.param is not None:
            return f"{self.param}[{', '.join(self.dims)}]"
        return f"{self.value:g} ({self.why})"


@dataclass(frozen=True)
class Side:
    """A variable as a source names it."""

    var: str
    dims: tuple[str, ...]
    divide_by: tuple[Scale, ...] = ()


@dataclass(frozen=True)
class VariableMap:
    name: str
    a: Side
    b: Side
    tol: Tolerance

    def side(self, s: str) -> Side:
        return self.a if s == "a" else self.b


@dataclass(frozen=True)
class CellExclusion:
    """Cells of the variable ``variable`` (common name) that are not compared.

    ``where`` goes from a dim (in the common order, that of A) to the elements it takes;
    ``periods`` is ``None`` if the exclusion holds for every period.
    """

    variable: str
    where: dict[str, frozenset[str]]
    periods: frozenset[str] | None
    why: str

    def matches(self, dims: tuple[str, ...], period: str, index: Index) -> bool:
        if self.periods is not None and period not in self.periods:
            return False
        return all(
            e in self.where[d]
            for d, e in zip(dims, index, strict=True)
            if d in self.where
        )


@dataclass(frozen=True)
class Mapping:
    variables: tuple[VariableMap, ...]
    thresholds: tuple[float, ...]
    periods: dict[str, dict[str, str]]
    sets: dict[str, dict[str, dict[str, str]]]
    excluded: dict[str, str]  # whole variables -> why
    cell_exclusions: tuple[CellExclusion, ...] = ()
    # set -> side -> prefixes to remove (strip_prefix)
    prefixes: dict[str, dict[str, tuple[str, ...]]] = field(default_factory=dict)

    def params(self, side: str) -> list[str]:
        """The parameters of ``side`` that ``divide_by`` needs (each once)."""
        names = (
            sc.param
            for v in self.variables
            for sc in v.side(side).divide_by
            if sc.param is not None
        )
        return list(dict.fromkeys(names))

    def period_name(self, side: str, period: str) -> str:
        return self.periods.get(side, {}).get(period, period)

    def element_name(self, side: str, set_name: str, element: str) -> str:
        explicit = self.sets.get(set_name, {}).get(side, {})
        if element in explicit:
            return explicit[element]
        for prefix in self.prefixes.get(set_name, {}).get(side, ()):
            if element.startswith(prefix):
                return element[len(prefix) :]
        return element

    @classmethod
    def builtin(cls, name: str) -> Mapping:
        """A map that comes with equilibria (``compare/maps/<name>.yaml``)."""
        path = Path(__file__).with_name("maps") / f"{name}.yaml"
        if not path.exists():
            have = sorted(p.stem for p in path.parent.glob("*.yaml"))
            raise MappingError(f"there is no map {name!r} (there are: {have})")
        return cls.from_yaml(path)

    @classmethod
    def from_yaml(cls, path: str | Path) -> Mapping:
        import yaml

        data = yaml.safe_load(Path(path).read_text())
        if not isinstance(data, dict):
            raise MappingError(f"{path}: the map must be a YAML dictionary")
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data: AbcMapping[str, Any]) -> Mapping:
        unknown = set(data) - {"periods", "sets", "variables", "exclude", "thresholds"}
        if unknown:
            raise MappingError(f"unknown keys in the map: {sorted(unknown)}")
        variables = tuple(_variable(v) for v in _required(data, "variables", "map"))
        names = [v.name for v in variables]
        dup = {n for n in names if names.count(n) > 1}
        if dup:
            raise MappingError(f"repeated variables in the map: {sorted(dup)}")
        thresholds = tuple(
            _positive(t, "thresholds") for t in _required(data, "thresholds", "map")
        )
        if not thresholds:
            raise MappingError("thresholds: at least one threshold is needed")
        excluded: dict[str, str] = {}
        cell_exclusions: list[CellExclusion] = []
        by_name = {v.name: v for v in variables}
        for e in data.get("exclude") or []:
            var = str(_required(e, "var", "exclude"))
            why = e.get("why")
            if not isinstance(why, str) or not why.strip():
                raise MappingError(f"exclude {var!r}: the reason ('why') is missing")
            if "where" in e:
                cell_exclusions.append(_cell_exclusion(var, e["where"], why, by_name))
            else:
                excluded[var] = why
        clash = set(excluded) & set(names)
        if clash:
            raise MappingError(f"variables both compared and excluded: {sorted(clash)}")
        periods = {
            s: {str(k): str(v) for k, v in m.items()}
            for s, m in _sided(data.get("periods") or {}, "periods").items()
        }
        sets: dict[str, dict[str, dict[str, str]]] = {}
        prefixes: dict[str, dict[str, tuple[str, ...]]] = {}
        for name, per_side in (data.get("sets") or {}).items():
            for s, m in _sided(per_side or {}, f"sets.{name}").items():
                rule = m.get("strip_prefix")
                if "strip_prefix" in m:
                    prefixes.setdefault(str(name), {})[s] = _prefixes(
                        rule, f"sets.{name}.{s}.strip_prefix"
                    )
                sets.setdefault(str(name), {})[s] = {
                    str(k): str(v) for k, v in m.items() if k != "strip_prefix"
                }
        return cls(
            variables,
            thresholds,
            periods,
            sets,
            excluded,
            tuple(cell_exclusions),
            prefixes,
        )


def _required(d: Any, key: str, where: str) -> Any:
    if not isinstance(d, AbcMapping) or key not in d or d[key] is None:
        raise MappingError(f"{where}: {key!r} is missing")
    return d[key]


def _prefixes(x: Any, where: str) -> tuple[str, ...]:
    if not isinstance(x, list) or not x or not all(isinstance(p, str) and p for p in x):
        raise MappingError(f"{where}: must be a list of prefixes (text), not empty")
    return tuple(x)


def _positive(x: Any, where: str) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        raise MappingError(f"{where}: {x!r} is not a number") from None
    if not v > 0:
        raise MappingError(f"{where}: {v} must be > 0")
    return v


def _sided(d: Any, where: str) -> dict[str, AbcMapping[str, Any]]:
    if not isinstance(d, AbcMapping) or set(d) - set(SIDES):
        raise MappingError(f"{where}: the only sides are 'a' and 'b'")
    return {s: d[s] or {} for s in SIDES if s in d}


def _cell_exclusion(
    var: str, where: Any, why: str, by_name: dict[str, VariableMap]
) -> CellExclusion:
    at = f"exclude {var!r}"
    if var not in by_name:
        raise MappingError(
            f"{at}: an exclusion with 'where' must name a variable of the map"
        )
    if not isinstance(where, AbcMapping) or not where:
        raise MappingError(f"{at}: 'where' must be a dictionary, not empty")
    dims = by_name[var].a.dims
    if "period" in dims:
        raise MappingError(f"{at}: the dim 'period' clashes with the key of the period")
    unknown = set(where) - set(dims) - {"period"}
    if unknown:
        raise MappingError(
            f"{at}: 'where' names {sorted(unknown)}, which are not dims of the "
            f"variable {list(dims)}"
        )
    sets: dict[str, frozenset[str]] = {}
    for k, elems in where.items():
        if not isinstance(elems, list) or not elems:
            raise MappingError(f"{at}: where.{k} must be a list, not empty")
        sets[str(k)] = frozenset(str(x) for x in elems)
    periods = sets.pop("period", None)
    return CellExclusion(var, sets, periods, why)


def _scale(x: Any, dims: tuple[str, ...], where: str) -> Scale:
    if not isinstance(x, AbcMapping):
        raise MappingError(f"{where}: each scale is {{param, dims}} or {{value, why}}")
    if "param" in x:
        if set(x) - {"param", "dims"}:
            raise MappingError(f"{where}: unknown keys {sorted(set(x))}")
        pdims = tuple(str(d) for d in x.get("dims") or [])
        unknown = [d for d in pdims if d not in dims]
        if unknown:
            raise MappingError(
                f"{where}: {x['param']!r} uses dims {unknown}, which are not dims of the "
                f"variable {list(dims)}"
            )
        return Scale(param=str(x["param"]), dims=pdims)
    if "value" in x:
        if set(x) - {"value", "why"}:
            raise MappingError(f"{where}: unknown keys {sorted(set(x))}")
        why = x.get("why")
        if not isinstance(why, str) or not why.strip():
            raise MappingError(f"{where}: a constant needs its reason ('why')")
        return Scale(value=_positive(x["value"], where), why=why)
    raise MappingError(f"{where}: each scale is {{param, dims}} or {{value, why}}")


def _variable(v: Any) -> VariableMap:
    name = str(_required(v, "name", "variables"))
    where = f"variable {name!r}"
    sides = {}
    for s in SIDES:
        side = _required(v, s, where)
        dims = tuple(str(x) for x in _required(side, "dims", f"{where}.{s}"))
        if len(set(dims)) != len(dims):
            raise MappingError(f"{where}.{s}: repeated dims {list(dims)}")
        sides[s] = Side(
            str(_required(side, "var", f"{where}.{s}")),
            dims,
            tuple(
                _scale(x, dims, f"{where}.{s}.divide_by")
                for x in side.get("divide_by") or []
            ),
        )
    if sorted(sides["a"].dims) != sorted(sides["b"].dims):
        raise MappingError(
            f"{where}: the dims of a {list(sides['a'].dims)} and b "
            f"{list(sides['b'].dims)} are not the same"
        )
    tol = _required(v, "tol", where)
    rel = _required(tol, "rel", f"{where}.tol")
    floor = _required(tol, "abs_floor", f"{where}.tol")
    return VariableMap(
        name,
        sides["a"],
        sides["b"],
        Tolerance(
            _positive(rel, f"{where}.tol.rel"),
            _positive(floor, f"{where}.tol.abs_floor"),
        ),
    )
