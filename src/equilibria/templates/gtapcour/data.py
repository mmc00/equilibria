"""GTAPCOUR's data: gtap6's sets and values plus the Cournot headers.

GTAPCOUR (RunGTAP 3.75 IRTSPROF) reads gtap6's headers and three more:
``OLIG`` (``default.prm``; an oligopoly good where ``OLIG > 0``, the TABLO's
``OLIG_COMM``), ``CVR`` (the conjectural variation ``CV_RATIO``) and ``SCAL``
(fixed over variable cost, ``SCALE``), both over (OLIG_COMM, REG) in
``basedata.har``. ``default.prm`` holds RLFULL headers (#319).
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from equilibria.babel.har.checks import read_checked, stop
from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6.data import Gtap6Data, load_gtap6, resolve_source

DATASETS: tuple[str, ...] = ("gtapcour_28x3", "gtapcour_3x3", "gtapcour_10x10")
# Shipped in the wheel under _bundled/gtapcour (pyproject force-include): the
# base files of these datasets and gtapcour.tab. In a checkout, data/ holds them.
BUNDLED: tuple[str, ...] = ("gtapcour_28x3",)
BUNDLED_DIR = Path(__file__).resolve().parents[2] / "_bundled" / "gtapcour"


@dataclass(frozen=True)
class GtapcourData:
    """gtap6's data of the dataset and the Cournot headers."""

    base: Gtap6Data
    olig: tuple[str, ...]  # OLIG_COMM, in TRAD order
    cvr: np.ndarray  # (OLIG, REG)
    scal: np.ndarray  # (OLIG, REG)
    esubd: np.ndarray  # (TRAD,)
    esubm: np.ndarray  # (TRAD,)
    esubt: np.ndarray  # (PROD,)

    def __getattr__(self, name: str) -> object:
        """gtap6's data fields (``vfm``, ``trad``...) read through ``base``, so
        gtap6's parity helpers take a ``GtapcourData``."""
        if name == "base":
            raise AttributeError(name)
        return getattr(self.base, name)

    @property
    def noli_sect(self) -> tuple[str, ...]:
        """NOLI_SECT: the sectors that are not oligopolies, CGDS included."""
        return tuple(j for j in self.base.prod if j not in self.olig)

    def sets(self) -> dict[str, tuple[str, ...]]:
        """gtap6's TABLO sets plus OLIG_COMM and NOLI_SECT."""
        return {**self.base.sets(), "OLIG_COMM": self.olig, "NOLI_SECT": self.noli_sect}


def load_gtapcour(source: str | os.PathLike = "gtapcour_28x3") -> GtapcourData:
    """A GTAPCOUR base: gtap6's files plus the Cournot headers of ``source`` (a
    bundled base, a ``data/`` dataset or a folder, ``resolve_source``). A
    missing file is a ``FileNotFoundError`` that names the folder and the file.
    Cached by the resolved folder: edit a copy (``dataclasses.replace``)."""
    folder = resolve_source(
        source, bundled=BUNDLED, bundled_dir=BUNDLED_DIR, model="GTAPCOUR"
    )
    return _load(folder.resolve())


@cache
def _load(folder: Path) -> GtapcourData:
    dataset = folder.name
    base = load_gtap6(folder)
    prm = read_har(
        folder / "default.prm", select_headers=["OLIG", "ESBD", "ESBM", "ESBT"]
    )
    cour = read_har(folder / "basedata.har", select_headers=["CVR", "SCAL"])
    if "OLIG" not in prm:
        stop(folder / "default.prm", ["no header OLIG"])
    # GEMPACK drops size-1 axes: OLIG may be stored over (TRAD_COMM, OLIG)
    flag = np.asarray(prm["OLIG"].array, dtype=float)
    if flag.size == len(base.trad):
        flag = flag.reshape(-1)
    if flag.shape != (len(base.trad),):
        raise ValueError(f"{dataset}: OLIG is {flag.shape}, TRAD has {len(base.trad)}")
    olig = tuple(i for i, f in zip(base.trad, flag, strict=True) if f > 0)
    if not olig:
        stop(folder / "default.prm", ["OLIG marks no good as an oligopoly"])
    # over the goods OLIG flags, in TRAD order: another flag moves every row
    cournot = read_checked(
        cour, {"OLIG": olig, "REG": base.reg}, folder / "basedata.har",
        {"CVR": "OLIG REG", "SCAL": "OLIG REG"}, {}, (),
    )  # fmt: skip
    return GtapcourData(
        base=base, olig=olig, cvr=cournot["CVR"], scal=cournot["SCAL"],
        esubd=np.asarray(prm["ESBD"].array, dtype=float),
        esubm=np.asarray(prm["ESBM"].array, dtype=float),
        esubt=np.asarray(prm["ESBT"].array, dtype=float),
    )  # fmt: skip
