"""GTAP 6.2's data: the sets, value headers and parameters of a dataset.

``gtap.tab`` reads its sets from ``sets.har`` (H1 regions, H2 traded goods,
MARG margins, H9 capital goods, H6 endowments), 25 value coefficients from
``basedata.har`` and 11 parameters from ``default.prm``. The derived sets are
the TABLO's: NMRG = TRAD - MARG, PROD = TRAD + CGDS, DEMD = ENDW + TRAD, NSAV =
DEMD + CGDS, ENDWS = endowments with SLUG > 0, ENDWM the others, ENDWC the
TABLO's literal ``(capital)`` (matched without case). Every array is read as
float64 at once (the HAR files are float32).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np

from equilibria.babel.har.checks import check_members
from equilibria.babel.har.reader import read_har
from equilibria.sources import dataset_dir, has_dataset, iter_sources
from equilibria.templates.gtap6.data_checks import check_basedata, check_elasticities

DATASETS: tuple[str, ...] = ("gtap6_3x3", "gtap6_10x7", "gtap6_20x41")
# Shipped in the wheel under _bundled/gtap6 (pyproject force-include): the
# base files of these datasets and gtap.tab. In a checkout, data/ holds them.
BUNDLED: tuple[str, ...] = ("gtap6_3x3",)
BUNDLED_DIR = Path(__file__).resolve().parents[2] / "_bundled" / "gtap6"
BASE_FILES: tuple[str, ...] = ("basedata.har", "sets.har", "default.prm")
# the value coefficients of gtap.tab: attribute -> basedata.har header
VALUES: dict[str, str] = {
    "save": "SAVE", "vdga": "VDGA", "vdgm": "VDGM", "viga": "VIGA",
    "vigm": "VIGM", "vdpa": "VDPA", "vdpm": "VDPM", "vipa": "VIPA",
    "vipm": "VIPM", "evoa": "EVOA", "evfa": "EVFA", "vdfa": "VDFA",
    "vifa": "VIFA", "vfm": "VFM", "vifm": "VIFM", "vdfm": "VDFM",
    "vdep": "VDEP", "vims": "VIMS", "viws": "VIWS", "vxwd": "VXWD",
    "vxmd": "VXMD", "vst": "VST", "vkb": "VKB", "vtwr": "VTWR",
    "dparsum": "DPSM",
}  # fmt: skip
PARAMS: dict[str, str] = {
    "esubd": "ESBD", "incpar": "INCP", "subpar": "SUBP", "esubt": "ESBT",
    "esubva": "ESBV", "etrae": "ETRE", "rorflex": "RFLX", "esubm": "ESBM",
}  # fmt: skip
# the sets of gtap.tab the files are read with -> sets.har header
SETS: dict[str, str] = {
    "REG": "H1", "TRAD": "H2", "MARG": "MARG", "CGDS": "H9", "ENDW": "H6",
}  # fmt: skip
CAPITAL = "capital"  # gtap.tab: Set ENDWC_COMM (capital)


@dataclass(frozen=True)
class Gtap6Data:
    """One dataset: sets (tuples of names) and arrays (float64), indexed as in
    the TABLO (``vdfm(i,j,r)`` is ``(TRAD, PROD, REG)``)."""

    dataset: str
    reg: tuple[str, ...]
    trad: tuple[str, ...]
    marg: tuple[str, ...]
    cgds: tuple[str, ...]
    endw: tuple[str, ...]
    slug: np.ndarray
    save: np.ndarray
    vdga: np.ndarray
    vdgm: np.ndarray
    viga: np.ndarray
    vigm: np.ndarray
    vdpa: np.ndarray
    vdpm: np.ndarray
    vipa: np.ndarray
    vipm: np.ndarray
    evoa: np.ndarray
    evfa: np.ndarray
    vdfa: np.ndarray
    vifa: np.ndarray
    vfm: np.ndarray
    vifm: np.ndarray
    vdfm: np.ndarray
    vdep: np.ndarray
    vims: np.ndarray
    viws: np.ndarray
    vxwd: np.ndarray
    vxmd: np.ndarray
    vst: np.ndarray
    vkb: np.ndarray
    vtwr: np.ndarray
    dparsum: np.ndarray
    esubd: np.ndarray
    incpar: np.ndarray
    subpar: np.ndarray
    esubt: np.ndarray
    esubva: np.ndarray
    etrae: np.ndarray
    rorflex: np.ndarray
    esubm: np.ndarray
    rordelta: int
    folder: Path | None = None  # where the base was read

    @property
    def nmrg(self) -> tuple[str, ...]:
        return tuple(i for i in self.trad if i not in self.marg)

    @property
    def prod(self) -> tuple[str, ...]:
        return (*self.trad, *self.cgds)

    @property
    def demd(self) -> tuple[str, ...]:
        return (*self.endw, *self.trad)

    @property
    def nsav(self) -> tuple[str, ...]:
        return (*self.demd, *self.cgds)

    @property
    def endws(self) -> tuple[str, ...]:
        return tuple(e for e, s in zip(self.endw, self.slug, strict=True) if s > 0)

    @property
    def endwm(self) -> tuple[str, ...]:
        return tuple(e for e in self.endw if e not in self.endws)

    @property
    def endwc(self) -> tuple[str, ...]:
        return tuple(e for e in self.endw if e.lower() == CAPITAL)

    def sets(self) -> dict[str, tuple[str, ...]]:
        """Every set of gtap.tab by its TABLO name."""
        return {
            "REG": self.reg, "TRAD_COMM": self.trad, "MARG_COMM": self.marg,
            "NMRG_COMM": self.nmrg, "CGDS_COMM": self.cgds,
            "ENDW_COMM": self.endw, "PROD_COMM": self.prod,
            "DEMD_COMM": self.demd, "NSAV_COMM": self.nsav,
            "ENDWS_COMM": self.endws, "ENDWM_COMM": self.endwm,
            "ENDWC_COMM": self.endwc,
        }  # fmt: skip


def model_folder() -> Path:
    """The GEMPACK model folder (``kind: model``, ``model: gtap6``)."""
    found = [r.path for r in iter_sources() if r.kind == "model" and r.model == "gtap6"]
    if len(found) != 1:
        raise FileNotFoundError(f"gtap6: expected one kind-model folder, {found}")
    return found[0]


def tablo() -> Path:
    """``gtap.tab``: the wheel's copy, else the repository's model folder."""
    bundled = BUNDLED_DIR / "gtap.tab"
    return bundled if bundled.is_file() else model_folder() / "gtap.tab"


def resolve_source(
    source: str | os.PathLike,
    *,
    bundled: tuple[str, ...] = BUNDLED,
    bundled_dir: Path = BUNDLED_DIR,
    model: str = "GTAP 6",
) -> Path:
    """The folder of a base, looked up in this order: a base shipped in the
    package (``bundled`` under ``bundled_dir``), a dataset of the repository
    ``data/`` folder, and an existing folder (gtapcour passes its own)."""
    name = os.fspath(source)
    if os.sep not in name:
        named = _named_source(name, bundled, bundled_dir)
        if named is not None:
            return named
    if Path(name).is_dir():
        return Path(name)
    raise FileNotFoundError(
        f"{model} source {name!r} not found: it is not a bundled base "
        f"({', '.join(bundled)}), not a dataset of the repository data/ folder, "
        f"and not an existing folder"
    )


def _names(header: Any) -> tuple[str, ...]:
    return tuple(str(x).strip() for x in np.asarray(header.array).ravel())


@cache
def _named_source(
    name: str, bundled: tuple[str, ...], bundled_dir: Path
) -> Path | None:
    """The folder of a bundled base or a ``data/`` dataset (cached: looking a
    dataset up reads every ``source.yaml``)."""
    folder = bundled_dir / name
    if name in bundled and folder.is_dir():
        return folder
    return dataset_dir(name) if has_dataset(name) else None


def load_gtap6(source: str | os.PathLike) -> Gtap6Data:
    """A GTAP 6 base: ``basedata.har``, ``sets.har`` and ``default.prm`` of
    ``source`` (a bundled base, a ``data/`` dataset or a folder,
    ``resolve_source``). A missing file is a ``FileNotFoundError`` that names
    the folder and the file; wrong data are a ``ValueError`` that names the
    account and the cell (``data_checks``)."""
    folder = resolve_source(source)
    for name in BASE_FILES:
        if not (folder / name).is_file():
            raise FileNotFoundError(f"{folder} has no {name} (needed to load GTAP 6)")
    # cached by the resolved folder: a relative path read after a chdir is
    # another base; the object is shared, so edit a copy (dataclasses.replace)
    return _load(folder.resolve(), folder.name)


@cache
def _load(folder: Path, dataset: str) -> Gtap6Data:
    sets = read_har(folder / "sets.har", select_headers=list(SETS.values()))
    base = read_har(folder / "basedata.har", select_headers=list(VALUES.values()))
    prm = read_har(
        folder / "default.prm", select_headers=[*PARAMS.values(), "SLUG", "RDLT"]
    )
    members = {s: _names(sets[h]) if h in sets else () for s, h in SETS.items()}
    check_members(members, folder / "sets.har", subsets={"MARG": "TRAD"})
    reg, trad, marg, cgds, endw = members.values()
    if len(cgds) != 1:
        raise ValueError(f"{dataset}: CGDS is not one element: {', '.join(cgds)}")
    members["PROD"] = (*trad, *cgds)
    check_basedata(base, members, folder / "basedata.har")
    check_elasticities(prm, members, folder / "default.prm")

    def arr(h: Any) -> np.ndarray:
        return np.asarray(h.array, dtype=np.float64)

    values = {k: arr(base[h]) for k, h in VALUES.items()}
    params = {k: arr(prm[h]) for k, h in PARAMS.items()}
    rordelta = int(np.asarray(prm["RDLT"].array).ravel()[0])
    slug = np.asarray(prm["SLUG"].array).ravel().astype(int)
    out = Gtap6Data(
        dataset=dataset, reg=reg, trad=trad, marg=marg, cgds=cgds, endw=endw,
        slug=slug, rordelta=rordelta, folder=folder, **values, **params,
    )  # fmt: skip
    if len(out.endwc) != 1:
        raise ValueError(f"{dataset}: no endowment named {CAPITAL!r} in {endw}")
    return out
