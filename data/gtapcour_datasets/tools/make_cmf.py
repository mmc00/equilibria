"""Write the .cmf files of the GTAPCOUR references on gtapcour_3x3 and gtapcour_7x5 (MAR-290).

Six experiments per dataset (maintainer, 2026-12-11): three shocks, each in the
closures of IRTSPROF's ftnefenr.exp and ftenfenr.exp (no entry or entry/exit;
full employment, no tax replacement):

- ``ft<closure>``: a free trade area, the home region's tariffs on manufactures
  (MNFC_COMM) from the partner eliminated;
- ``ml<closure>``: every tariff rate cut by 30 %;
- ``prod_<closure>``: productivity of the non-oligopoly sectors in the home
  region, +2 % as in the 28x3, +0.5 % on gtapcour_7x5 (``Regions.prod``).

Why 0.5 % on gtapcour_7x5: NatRes is used by EXTRACT alone in SAFRICA and
RESTSAF, so its split over the sectors that do not use it is undetermined and
gtapcour.exe gives pfe and pmes of (NatRes, CGDS) in those regions an arbitrary
value (5.9e16 to 1.3e37 in the ft and ml runs); at +2 % it passes float32 and the
program stops with an arithmetic overflow; at +0.5 % it is 5e15. Those cells
have a zero base and are not compared.

The home region and the partner play the 28x3's MOR and EU (``REGIONS``). Each
.cmf follows data/gtapcour_shocks/tools/make_cmf.py:
the file statements, the settings, a cmfstart with this dataset's xset lines (the
names IRTSPROF's closures use: MOR_REG, NMOR_REG, EU_REG, NEU_REG, MNFC_COMM,
NMNF_COMM, PFOD_COMM, USKL_COMM, NUSK_COMM), the closure line for line from the
.exp, and the tariff shocks as explicit cells, tms = 100 * ((1 + (1 + r) t) /
(1 + t) - 1) with t = VIMS/VIWS - 1. Gragg 20-40-60.

    uv run python data/gtapcour_datasets/tools/make_cmf.py          # write
    uv run python data/gtapcour_datasets/tools/make_cmf.py --check  # compare
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT

MODEL = (
    "gtapcour/gempack_rungtap375_irtsprof"  # the closures (.exp), under the data root
)
CMF_DIR = "gtapcour_datasets/cmf"  # <CMF_DIR>/<dataset>/<experiment>.cmf
EOL = "\r\n"
FILES = {"gtapsets": "sets.har", "gtapdata": "basedata.har", "gtapparm": "default.prm"}
METHOD = ("method = gragg;", "steps = 20 40 60;")
SETTINGS = ("harwell parameter = 0.1;", "nrp = yes;  ! Don't reuse pivots.",
            "check-on-read all = no;")  # fmt: skip
CMFSTART = ("iz1 = no ;", "NDS = yes; ! no displays",
            "Extrapolation accuracy file = NO ;", "CPU = yes;")  # fmt: skip
CLOSURES = ("nefenr", "enfenr")
RATE = {"ft": -1.00, "ml": -0.30}


@dataclass(frozen=True)
class Regions:
    home: str  # the 28x3's MOR
    partner: str  # the 28x3's EU
    mnfc: tuple[str, ...]  # MNFC_COMM: the FTA's goods
    pfod: tuple[str, ...]  # PFOD_COMM (food manufactures; only defined, as in the 28x3)
    unskilled: str  # USKL_COMM
    prod: float = 2.0  # the productivity shock, percent


REGIONS = {
    "gtapcour_3x3": Regions("USA", "EU", ("mnfcs",), ("food",), "Labor"),
    "gtapcour_7x5": Regions("SAFRICA", "EUNION", ("LITMNFC", "TECHMNFC", "HVYMNFC"),
                            ("FOOD",), "UnskLab", prod=0.5),
}  # fmt: skip
EXPERIMENTS = tuple(f"{k}{c}" for k in ("ft", "ml") for c in CLOSURES) + tuple(
    f"prod_{c}" for c in CLOSURES
)


def _q(*names: str) -> str:
    return ",".join(f'"{n}"' for n in names)


def _sets(root: Path, dataset: str) -> tuple[list[str], list[str]]:
    har = read_har(root / "gtapcour" / dataset / "sets.har", ["H1", "H2"])
    return ([str(e).strip() for e in har["H1"].array],
            [str(e).strip() for e in har["H2"].array])  # fmt: skip


def power_change(root: Path, dataset: str, rate: float) -> np.ndarray:
    """tms(i,r,s) in percent for a change ``rate`` of the tariff rate (-1 = elimination)."""
    base = read_har(root / "gtapcour" / dataset / "basedata.har", ["VIMS", "VIWS"])
    vims = np.asarray(base["VIMS"].array, dtype=float)
    viws = np.asarray(base["VIWS"].array, dtype=float)
    t = np.divide(vims, viws, out=np.ones_like(vims), where=viws > 0) - 1.0
    return 100.0 * ((1.0 + (1.0 + rate) * t) / (1.0 + t) - 1.0)


def cmfstart(r: Regions) -> list[str]:
    return [*CMFSTART, "",
            f"xset MOR_REG # home region # ({r.home});", "xsubset MOR_REG is subset of REG;",
            "xset NMOR_REG # other regions # = REG - MOR_REG;",
            f"xset EU_REG # partner # ({r.partner});", "xsubset EU_REG is subset of REG;",
            "xset NEU_REG # non-partner # = REG - EU_REG;", "",
            f"xset MNFC_COMM # manufactures # ({','.join(r.mnfc)});",
            "xsubset MNFC_COMM is subset of TRAD_COMM;",
            "xset NMNF_COMM # non-manufactures # = TRAD_COMM - MNFC_COMM;",
            f"xset PFOD_COMM # food manufactures # ({','.join(r.pfod)});",
            "xsubset PFOD_COMM is subset of TRAD_COMM;", "",
            f"xset USKL_COMM # unskilled labor # ({r.unskilled});",
            "xsubset USKL_COMM is subset of ENDW_COMM;",
            "xset NUSK_COMM # other endowments # = ENDW_COMM - USKL_COMM;"]  # fmt: skip


def _closure(root: Path, closure: str) -> list[str]:
    src = (root / MODEL / f"ft{closure}.exp").read_bytes().decode("ascii").split(EOL)
    low = [ln.strip().lower() for ln in src]
    start = next(i for i, ln in enumerate(low) if ln == "exogenous")
    end = next(i for i, ln in enumerate(low) if ln.startswith("rest endogenous"))
    return src[start : end + 1]


def shocks(root: Path, dataset: str, exp: str) -> tuple[str, list[str]]:
    r = REGIONS[dataset]
    if exp.startswith("prod_"):
        return (f"Productivity of the non-oligopoly sectors in {r.home} +{r.prod:g} %",
                [f'shock aoall(NOLI_SECT,"{r.home}") = uniform {r.prod:g};'])  # fmt: skip
    reg, com = _sets(root, dataset)
    x = power_change(root, dataset, RATE[exp[:2]])
    if exp.startswith("ft"):
        desc = f"FTA: {r.home}'s tariffs on manufactures from {r.partner} eliminated"
        cells = [(i, r.partner, r.home) for i in r.mnfc]
    else:
        desc = "Every tariff rate cut by 30 %"
        cells = [(i, a, b) for i in com for a in reg for b in reg]
    return desc, [
        f"shock tms({_q(*c)}) = {float(x[com.index(c[0]), reg.index(c[1]), reg.index(c[2])])!r};"
        for c in cells
    ]


def cmf_text(dataset: str, exp: str, *, root: Path = DATA_ROOT) -> str:
    closure = exp.removeprefix("prod_")[-6:]
    desc, lines = shocks(root, dataset, exp)
    out = [f"! {exp}.cmf: GTAPCOUR (IRTSPROF) on {dataset}, written by "
           "data/gtapcour_datasets/tools/make_cmf.py",
           f"! the closure of ft{closure}.exp of RunGTAP 3.75; Gragg 20-40-60", "",
           "auxiliary files = gtapcour;", *METHOD, *SETTINGS, ""]  # fmt: skip
    out += [f"file {k} = {v};" for k, v in FILES.items()]
    out += ["", *cmfstart(REGIONS[dataset]), ""]
    out += _closure(root, closure)
    out += ["", *lines, "", f"verbal description = {desc};", "",
            "updated file gtapdata = <cmf>_data.har;", ""]  # fmt: skip
    return EOL.join(out)


def cmf_path(dataset: str, exp: str, *, root: Path = DATA_ROOT) -> Path:
    return root / CMF_DIR / dataset / f"{exp}.cmf"


def files(root: Path = DATA_ROOT) -> dict[Path, bytes]:
    return {cmf_path(d, e, root=root): cmf_text(d, e, root=root).encode("ascii")
            for d in REGIONS for e in EXPERIMENTS}  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare, write nothing")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = ap.parse_args(argv)
    bad = 0
    every = files(args.data_root)
    for path, data in every.items():
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                print(f"differs: {path}", file=sys.stderr)
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    if args.check:
        print(f"{len(every) - bad}/{len(every)} .cmf files as generated")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
