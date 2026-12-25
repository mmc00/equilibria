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

from equilibria.babel.har.checks import check_members, read_checked, stop
from equilibria.babel.har.reader import read_har
from equilibria.babel.sam_checks import SHOWN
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
HEADERS = {"USE": "COM SRC USR", "FACT": "FAC IND", "SIG": "COM"}
# simple.tab: Assertion # Check data balance # (all,q,SEC) ABS[DIFF(q)]<0.001
MAX_DIFF = 0.001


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
    return read_simple(model_har(dataset), dataset)


def read_simple(path: Path, dataset: str) -> SimpleData:
    """The data of one HAR. Wrong data are a ``ValueError`` that names the file and each
    problem (MAR-330)."""
    h = read_har(path, select_headers=["SEC", *HEADERS])
    stop(path, [f"no header {n}" for n in ("SEC", *HEADERS) if n not in h])
    coms = tuple(str(x).strip() for x in h["SEC"].array)
    check_members({"SEC": coms}, path)
    users = (*coms, *LOCFIN, EXPORTS)
    members = {
        "COM": coms, "IND": coms, "SRC": SOURCES, "USR": users, "FAC": FACTORS,
    }  # fmt: skip
    problems = []
    for name, spec in HEADERS.items():
        for axis, have in zip(spec.split(), h[name].set_elements, strict=False):
            labels = tuple(str(x).strip() for x in have)
            if labels and labels != members[axis]:
                problems.append(
                    f"{name}: its {axis} is {', '.join(labels)}; "
                    f"SIMPLE's is {', '.join(members[axis])}"
                )
    stop(path, problems)
    arrays = read_checked(h, members, path, HEADERS, {}, ())
    data = SimpleData(
        dataset=dataset,
        coms=coms,
        facs=FACTORS,
        users=users,
        use=arrays["USE"],
        factor=arrays["FACT"],
        sigma=arrays["SIG"],
    )
    stop(path, _wrong_flows(data))
    return data


def _wrong_flows(data: SimpleData) -> list[str]:
    """What the model cannot start from: a sector that costs nothing, an import that is
    exported (``simple.tab`` has no equation for it), and costs that are not sales."""
    costs, sales = data.costs()[: len(data.inds)], data.sales()[:, 0]
    problems = [
        f"{c} is imported and exported: USE({c},{SOURCES[1]},{EXPORTS}) is {v:,.6g}"
        for c, v in zip(data.coms, data.use[:, 1, -1], strict=True)
        if v != 0
    ]
    for c, cost, sale in zip(data.coms, costs, sales, strict=True):
        if cost == 0:
            problems.append(f"{c} has no costs: nothing produces it")
        elif abs(cost - sale) >= MAX_DIFF:
            problems.append(
                f"{c} does not balance: it costs {cost:,.6g} and its sales are "
                f"{sale:,.6g}, {abs(cost - sale):,.6g} apart"
            )
    more = len(problems) - SHOWN
    return problems[:SHOWN] + ([f"and {more} more like these"] if more > 0 else [])
