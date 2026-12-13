"""The updated GTAP 6 database of a run: GEMPACK's ``updated.har``, written by us.

GEMPACK ends a run by turning each value coefficient of ``gtap6.tab`` into its
post-shock value and writes the database again (``updated file gtapdata``); a
second run that reads it starts where the first one ended (consecutive
periods). ``VALUE_HEADERS`` are the 24 value headers a run moves, each read off
a ``reports.State`` in the database's units (``STATE_OF``); the parity compares
them against GEMPACK's ``updated.har`` (``parity.compare_run``). Every other
header of ``basedata.har`` (``DPSM``, ``DVER``, a model's own headers) is
copied unless the caller gives its new value, as GTAPCOUR does for ``CVR`` and
``SCAL``.
"""

from __future__ import annotations

import dataclasses
import shutil
from collections.abc import Callable, Mapping
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.babel.har.symbols import HeaderArray
from equilibria.babel.har.writer import write_har
from equilibria.templates.gtap6.reports import State

VALUE_HEADERS: tuple[str, ...] = (
    "SAVE", "VDGA", "VDGM", "VIGA", "VIGM", "VDPA", "VDPM", "VIPA", "VIPM", "EVOA",
    "EVFA", "VDFA", "VIFA", "VFM", "VIFM", "VDFM", "VDEP", "VIMS", "VIWS", "VXWD",
    "VXMD", "VST", "VKB", "VTWR",
)  # fmt: skip
STATE_OF: dict[str, Callable[[State], np.ndarray]] = {
    "SAVE": lambda s: s.save, "VDGA": lambda s: s.vdga, "VDGM": lambda s: s.vdgm,
    "VIGA": lambda s: s.viga, "VIGM": lambda s: s.vigm, "VDPA": lambda s: s.vdpa,
    "VDPM": lambda s: s.vdpm, "VIPA": lambda s: s.vipa, "VIPM": lambda s: s.vipm,
    "EVOA": lambda s: s.evoa, "EVFA": lambda s: s.evfa, "VDFA": lambda s: s.vdfa,
    "VIFA": lambda s: s.vifa, "VFM": lambda s: s.vfm, "VIFM": lambda s: s.vifm,
    "VDFM": lambda s: s.vdfm, "VDEP": lambda s: s.vdep, "VIMS": lambda s: s.vims,
    "VIWS": lambda s: s.viws, "VXWD": lambda s: s.vxwd, "VXMD": lambda s: s.vxmd,
    "VST": lambda s: s.vst, "VKB": lambda s: s.vkb, "VTWR": lambda s: s.vtmfsd,
}  # fmt: skip
# the files of a database folder besides basedata.har (load_gtap6 reads
# sets.har and default.prm; baserate.har is kept when there is one)
OTHER_FILES: tuple[str, ...] = ("sets.har", "default.prm", "baserate.har")


def state_values(state: State) -> dict[str, np.ndarray]:
    """The 24 value headers at ``state``, in the database's units."""
    return {h: np.asarray(STATE_OF[h](state), dtype=float) for h in VALUE_HEADERS}


def updated_headers(
    basedata: Path, values: Mapping[str, np.ndarray]
) -> dict[str, HeaderArray]:
    """Every header of ``basedata``, those named in ``values`` replaced (each
    reshaped to the stored header, its dtype kept); a value that names no
    header, or has another number of cells, raises."""
    base = read_har(basedata)
    unknown = sorted(set(values) - set(base))
    if unknown:
        raise ValueError(f"{basedata}: no header {unknown}")
    out = dict(base)
    for h, new in values.items():
        stored = base[h].array
        arr = np.asarray(new, dtype=float)
        if arr.size != stored.size:
            raise ValueError(f"{h}: {arr.shape} for a header of shape {stored.shape}")
        out[h] = dataclasses.replace(
            base[h], array=arr.reshape(stored.shape).astype(stored.dtype)
        )
    return out


def write_updated_database(
    source: Path, values: Mapping[str, np.ndarray], folder: Path
) -> Path:
    """A database folder for the next period: ``source``'s other files copied
    and its ``basedata.har`` with ``values`` written to ``folder``."""
    folder.mkdir(parents=True, exist_ok=True)
    for name in OTHER_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, folder / name)
    write_har(folder / "basedata.har", updated_headers(source / "basedata.har", values))
    return folder
