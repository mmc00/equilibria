"""GTAPCOUR's data: gtap6's sets and values plus the Cournot headers.

GTAPCOUR (RunGTAP 3.75 IRTSPROF) reads gtap6's headers and three more:
``OLIG`` (``default.prm``; an oligopoly good where ``OLIG > 0``, the TABLO's
``OLIG_COMM``), ``CVR`` (the conjectural variation ``CV_RATIO``) and ``SCAL``
(fixed over variable cost, ``SCALE``), both over (OLIG_COMM, REG) in
``basedata.har``. ``default.prm`` holds RLFULL headers (#319).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.templates.gtap6.data import Gtap6Data, data_folder, load_gtap6

DATASETS: tuple[str, ...] = ("gtapcour_28x3",)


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


def load_gtapcour(dataset: str | Path = "gtapcour_28x3") -> GtapcourData:
    folder = data_folder(dataset)
    base = load_gtap6(dataset)
    prm = read_har(
        folder / "default.prm", select_headers=["OLIG", "ESBD", "ESBM", "ESBT"]
    )
    cour = read_har(folder / "basedata.har", select_headers=["CVR", "SCAL"])
    # GEMPACK drops size-1 axes: comex_gtap stores OLIG over (TRAD_COMM, OLIG)
    flag = np.asarray(prm["OLIG"].array, dtype=float)
    if flag.size == len(base.trad):
        flag = flag.reshape(-1)
    if flag.shape != (len(base.trad),):
        raise ValueError(f"{dataset}: OLIG is {flag.shape}, TRAD has {len(base.trad)}")
    olig = tuple(i for i, f in zip(base.trad, flag, strict=True) if f > 0)
    cvr = np.asarray(cour["CVR"].array, dtype=float)
    scal = np.asarray(cour["SCAL"].array, dtype=float)
    for name, arr in (("CVR", cvr), ("SCAL", scal)):
        if arr.shape != (len(olig), len(base.reg)):
            raise ValueError(f"{dataset}: {name} is {arr.shape}, not (OLIG, REG)")
    return GtapcourData(
        base=base, olig=olig, cvr=cvr, scal=scal,
        esubd=np.asarray(prm["ESBD"].array, dtype=float),
        esubm=np.asarray(prm["ESBM"].array, dtype=float),
        esubt=np.asarray(prm["ESBT"].array, dtype=float),
    )  # fmt: skip
