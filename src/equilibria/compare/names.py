"""Dictionary of names: which family of equilibria is which one of the reference model.

ADR-0009. One row per family of equations or variables, with no default rule: a name that is
the same on both sides has its row too. What is not in the dictionary is not paired
(``lookup`` gives ``None``).

Form (``compare/maps/<model>_names.yaml``)::

    model: gtap7
    equations:
      - {gams: paeq, equilibria: eq_paa}
      - {gams: xaceq, equilibria: eq_xc, gams_fixed: {h: hhd}}
      - {gams: walraseq, equilibria: eq_walras, equilibria_extra: [t]}
      - {gams: pmuveq, why: "..."}                  # only in GAMS
      - {gams: [axpeq, lambdandeq], why: "..."}    # several of one side, same reason
    variables:
      - {gams: xa, equilibria: xaa}

``gams_fixed`` has the GAMS indices fixed at one element (``xaceq(r,i,'hhd',t)`` is
``eq_xc(r,i,t)``); ``equilibria_extra``, the ones that only equilibria has. A row with one
side needs ``why``. A GAMS family can have several rows when equilibria writes each branch of
a conditional equation as its own row; an equilibria family has only one.
"""

from __future__ import annotations

from collections.abc import Mapping as AbcMapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from equilibria.compare.errors import MappingError

Side = Literal["gams", "equilibria"]
Kind = Literal["eq", "var"]

_SECTIONS: dict[str, Kind] = {"equations": "eq", "variables": "var"}
_KEYS = {"gams", "equilibria", "gams_fixed", "equilibria_extra", "why"}


@dataclass(frozen=True)
class NameEntry:
    """One row: a family of each side (or of one side, with the reason)."""

    kind: Kind
    gams: str | None
    equilibria: str | None
    gams_fixed: tuple[tuple[str, str], ...] = ()
    equilibria_extra: tuple[str, ...] = ()
    why: str = ""


@dataclass(frozen=True)
class NameDictionary:
    model: str
    entries: tuple[NameEntry, ...]

    def lookup_all(self, side: Side, kind: Kind, name: str) -> tuple[NameEntry, ...]:
        """Every row that names ``name`` on that side."""
        return tuple(
            e for e in self.entries if e.kind == kind and getattr(e, side) == name
        )

    def lookup(self, side: Side, kind: Kind, name: str) -> NameEntry | None:
        """The first row that names ``name`` on that side, or ``None``."""
        found = self.lookup_all(side, kind, name)
        return found[0] if found else None


def load_names(model: str) -> NameDictionary:
    """The dictionary that comes with equilibria (``compare/maps/<model>_names.yaml``)."""
    path = Path(__file__).with_name("maps") / f"{model}_names.yaml"
    if not path.exists():
        raise MappingError(f"there is no dictionary of names for {model!r}: {path}")
    return names_from_dict(yaml.safe_load(path.read_text()))


def names_from_dict(data: AbcMapping[str, Any]) -> NameDictionary:
    unknown = set(data) - {"model", *_SECTIONS}
    if unknown:
        raise MappingError(f"unknown keys: {sorted(unknown)}")
    entries: list[NameEntry] = []
    for section, kind in _SECTIONS.items():
        for row in data.get(section) or []:
            entries.extend(_rows(kind, row))
    _check_unique(entries)
    return NameDictionary(model=str(data["model"]), entries=tuple(entries))


def _rows(kind: Kind, row: AbcMapping[str, Any]) -> list[NameEntry]:
    unknown = set(row) - _KEYS
    if unknown:
        raise MappingError(f"{dict(row)}: unknown keys {sorted(unknown)}")
    gams, eqb, why = row.get("gams"), row.get("equilibria"), row.get("why") or ""
    if gams is None and eqb is None:
        raise MappingError(f"{dict(row)}: a row with no side")
    if (gams is None or eqb is None) and not why:
        raise MappingError(f"{dict(row)}: a row with one side and no 'why'")
    fixed = tuple((str(k), str(v)) for k, v in (row.get("gams_fixed") or {}).items())
    extra = tuple(str(x) for x in row.get("equilibria_extra") or ())
    if isinstance(gams, list) or isinstance(eqb, list):
        if gams is not None and eqb is not None:  # a list and a name
            raise MappingError(f"{dict(row)}: a list goes only in rows with one side")
        if fixed or extra:
            raise MappingError(f"{dict(row)}: a list has no indices")
        if isinstance(gams, list):
            return [NameEntry(kind, str(n), None, why=why) for n in gams]
        assert isinstance(eqb, list)
        return [NameEntry(kind, None, str(n), why=why) for n in eqb]
    return [
        NameEntry(
            kind=kind,
            gams=None if gams is None else str(gams),
            equilibria=None if eqb is None else str(eqb),
            gams_fixed=fixed,
            equilibria_extra=extra,
            why=why,
        )
    ]


def _check_unique(entries: list[NameEntry]) -> None:
    seen: dict[tuple[str, str], NameEntry] = {}
    for e in entries:
        if e.equilibria is not None:
            key = (e.kind, e.equilibria)
            if key in seen:
                raise MappingError(f"{e.equilibria!r} has two rows: {seen[key]}, {e}")
            seen[key] = e
    for e in entries:
        if e.gams is not None and e.equilibria is None:
            others = [o for o in entries if o is not e and o.kind == e.kind]
            if any(o.gams == e.gams for o in others):
                raise MappingError(
                    f"{e.gams!r} is declared as only in GAMS and is also paired"
                )
