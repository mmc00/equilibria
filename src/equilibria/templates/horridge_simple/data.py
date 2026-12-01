"""SIMPLE's data: the model HAR of a dataset, as arrays and sets.

``simple.tab`` reads ``USE(COM,SRC,USR)`` (header USE), ``FACTOR(FAC,IND)``
(FACT) and ``SIGMA(COM)`` (SIG); COM and IND are both the elements of header
SEC, and the final users are the TABLO's own ``(Hou, Gov, Inv, Exp)``. The
three datasets (``horridge_simple`` 5 sectors, ``horridge_simple_d050``,
``horridge_simple_d100``) hold one model HAR each, next to their ``source.yaml``;
the big ones are float32 and carry headers SIMPLE does not read (K, MOD, DIFF).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.sources import iter_sources

DATASETS: tuple[str, ...] = (
    "horridge_simple",
    "horridge_simple_d050",
    "horridge_simple_d100",
)
LOCFIN: tuple[str, ...] = ("Hou", "Gov", "Inv")
EXPORTS = "Exp"
SOURCES: tuple[str, ...] = ("dom", "imp")
FACTORS: tuple[str, ...] = ("Capital", "Labor")


@dataclass(frozen=True)
class SimpleData:
    """One dataset: the sets and the three coefficients read from the HAR."""

    dataset: str
    coms: tuple[str, ...]
    facs: tuple[str, ...]
    users: tuple[str, ...]  # IND + LOCFIN + Exp, the HAR's USR order
    use: np.ndarray  # (COM, SRC, USR)
    factor: np.ndarray  # (FAC, IND)
    sigma: np.ndarray  # (COM,)

    @property
    def inds(self) -> tuple[str, ...]:
        return self.coms

    @property
    def locfin(self) -> tuple[str, ...]:
        return LOCFIN

    @property
    def locusr(self) -> tuple[str, ...]:
        return (*self.inds, *LOCFIN)

    def costs(self) -> np.ndarray:
        """``COSTS(u)`` over LOCUSR: inputs, plus factor costs for industries."""
        n = len(self.locusr)
        out = self.use[:, :, :n].sum(axis=(0, 1))
        out[: len(self.inds)] += self.factor.sum(axis=0)
        return out

    def sales(self) -> np.ndarray:
        """``SALES(c,s)``: every user, exports included."""
        return self.use.sum(axis=2)


def model_folder(dataset: str) -> Path:
    """The folder of ``dataset``: SIMPLE's data folders are ``kind: model``
    (the TABLO, the HAR and the cmf files together), ``model`` = the name."""
    found = [r.path for r in iter_sources() if r.kind == "model" and r.model == dataset]
    if len(found) != 1:
        raise FileNotFoundError(f"{dataset}: expected one kind-model folder, {found}")
    return found[0]


def model_har(dataset: str) -> Path:
    """The one ``.har`` at the top of the dataset folder."""
    folder = model_folder(dataset)
    hars = sorted(folder.glob("*.har"))
    if len(hars) != 1:
        raise FileNotFoundError(f"{folder}: expected one model .har, found {hars}")
    return hars[0]


@cache
def load_simple(dataset: str) -> SimpleData:
    h = read_har(model_har(dataset), select_headers=["SEC", "USE", "FACT", "SIG"])
    coms = tuple(str(x).strip() for x in h["SEC"].array)
    com_e, src_e, usr_e = h["USE"].set_elements
    fac_e, ind_e = h["FACT"].set_elements
    users = tuple(str(x).strip() for x in usr_e)
    want_users = (*coms, *LOCFIN, EXPORTS)
    if tuple(com_e) != coms or tuple(ind_e) != coms or users != want_users:
        raise ValueError(f"{dataset}: the HAR's sets are not SIMPLE's")
    if tuple(src_e) != SOURCES or tuple(fac_e) != FACTORS:
        raise ValueError(f"{dataset}: sources {src_e} or factors {fac_e} unexpected")
    return SimpleData(
        dataset=dataset,
        coms=coms,
        facs=FACTORS,
        users=users,
        use=np.asarray(h["USE"].array, dtype=np.float64),
        factor=np.asarray(h["FACT"].array, dtype=np.float64),
        sigma=np.asarray(h["SIG"].array, dtype=np.float64),
    )
