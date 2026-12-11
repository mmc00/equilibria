"""GTAP v7 instruments by their GEMPACK names (``gempack_instruments.yaml``).

``gempack_instruments()["tms"]`` says that ``tms(i,s,d)`` of GEMPACK is the ShockBlock
instrument ``imptx(s,i,d)``; ``to_equilibria`` turns one GEMPACK cell into the
equilibria cells it reaches (one, or several when the GEMPACK variable is over fewer
sets, as ``tm(i,d)`` over every exporter).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import yaml

MAP_PATH = Path(__file__).with_name("gempack_instruments.yaml")


@dataclass(frozen=True)
class GempackInstrument:
    """One row of the map: ``index`` is ``None`` when the name cannot be shocked."""

    gempack: str
    equilibria: str | None
    kind: str
    dims: tuple[str, ...]
    index: tuple[int | str, ...] | None
    reason: str


def load_rows() -> list[dict[str, Any]]:
    """The raw rows of ``gempack_instruments.yaml``."""
    with MAP_PATH.open() as f:
        return yaml.safe_load(f)


@cache
def gempack_instruments() -> dict[str, GempackInstrument]:
    """Every row by lower-case GEMPACK name."""
    return {
        r["gempack"].lower(): GempackInstrument(
            gempack=r["gempack"],
            equilibria=r["equilibria"],
            kind=r["kind"],
            dims=tuple(r.get("dims", ())),
            index=tuple(r["index"]) if "index" in r else None,
            reason=r["reason"],
        )
        for r in load_rows()
    }


def to_equilibria(
    row: GempackInstrument,
    key: tuple[str, ...],
    sets: Mapping[str, Sequence[str]],
) -> list[tuple[str, ...]]:
    """The equilibria cells of ``row``'s instrument that the GEMPACK cell ``key``
    reaches; ``sets`` gives the members of the equilibria sets (``r``, ``i``, ``rp``...)
    a spreading index runs over."""
    if row.index is None:
        raise ValueError(f"{row.gempack} is not a shockable instrument: {row.reason}")
    cells: list[tuple[str, ...]] = [()]
    for item in row.index:
        if isinstance(item, int):
            choices: Sequence[str] = (key[item],)
        elif item.startswith("="):
            choices = (item[1:],)
        else:
            choices = sets[item[1:]]
        cells = [c + (x,) for c in cells for x in choices]
    return cells
