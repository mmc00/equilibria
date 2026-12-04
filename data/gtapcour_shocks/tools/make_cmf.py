"""Write the .cmf files of the GTAPCOUR GEMSIM references (MAR-274).

17 experiments: the 11 of the 12 .exp files of RunGTAP 3.75's IRTSPROF version
(gtapcour.exp is byte for byte ftenfenr.exp), and SHOCKS (prod, endow, exptax) in
the closures of ftnefenr and ftenfenr, written ``<shock>_<closure>``; all in
``data/gtapcour_shocks/cmf/gtapcour_28x3/<experiment>.cmf``. The experiment name is
the package's: ``ft`` (free trade area, Morocco-EU) or ``ml`` (multilateral, all
tariffs -30 %), ``en``/``ne`` (entry/exit or no entry), ``fe``/``un`` (full
employment or unemployment), ``nr``/``tr`` (no tax replacement or tax replacement).

Each .cmf is built from the package's files in data/gtapcour/gempack_rungtap375_irtsprof:

- the file statements for the three files gtapcour.tab declares (GTAPSETS,
  GTAPDATA, GTAPPARM), then ``cmfstart`` as it is (the settings and the xset and
  xsubset lines RunGTAP prepends to every run);
- ``method = gragg; steps = 20 40 60;`` instead of the .exp's Gragg 2-4-6 with
  automatic accuracy and subintervals (maintainer, 2026-12-04: Gragg 20-40-60 for
  every run);
- the closure, from ``Exogenous`` to ``Rest Endogenous ;``, line for line from the .exp;
- the shocks. The .exp writes two of them with RunGTAP sugar,
  ``Shock tms(...) = rate% -100 from file tms.shk;``. Here they are explicit
  cells, ``shock tms("i","r","s") = x;``, with the change of the tariff power
  x = 100 * ((1 + (1 + r) * t) / (1 + t) - 1) computed from the data: t = VIMS/VIWS
  - 1 for the good i from source r into destination s (tms(i,r,s) in gtapcour.tab)
  and r = -1.00 (FTA, MNFC_COMM from EU into MOR) or -0.30 (multilateral, every
  i, r, s). The six explicit food-manufacturing shocks of the FTA files stay as the
  .exp has them. The bare line ``nagrcostshare`` after the comment that ends in
  ``tms.shk *`` is part of that comment in intent, not a statement: it becomes a comment.

Settings besides cmfstart's (iz1 = no, nds, no extrapolation accuracy file, cpu):
the ones the GTAP 6.2 .cmf files carry, harwell parameter = 0.1, nrp = yes and
check-on-read all = no. cmfstart says iz1 = no (GTAP 6.2's init.cmf says yes);
cmfstart is kept.

    uv run python data/gtapcour_shocks/tools/make_cmf.py          # write
    uv run python data/gtapcour_shocks/tools/make_cmf.py --check  # compare
    uv run python data/gtapcour_shocks/tools/make_cmf.py --compare-shk tms.shk
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np

from equilibria.babel.har.reader import read_har
from equilibria.sources import DATA_ROOT

MODEL = "gtapcour/gempack_rungtap375_irtsprof"  # the package, under the data root
DATASET = "gtapcour/gtapcour_28x3"  # the data, under the data root
CMF_DIR = (
    "gtapcour_shocks/cmf/gtapcour_28x3"  # where the .cmf files go, under the data root
)
EOL = "\r\n"  # the package's line ends

# logical file of gtapcour.tab -> its file in the dataset folder
FILES = {"gtapsets": "sets.har", "gtapdata": "basedata.har", "gtapparm": "default.prm"}
METHOD = ("method = gragg;", "steps = 20 40 60;")
SETTINGS = ("harwell parameter = 0.1;", "nrp = yes;  ! Don't reuse pivots.",
            "check-on-read all = no;")  # fmt: skip
FTA = ("ftenfenr", "ftenfetr", "ftnefenr", "ftnefetr", "ftneuntr")
MULTI = ("mlenfenr", "mlenfetr", "mlenuntr", "mlnefenr", "mlnefetr", "mlneuntr")
# three shocks on other instruments (maintainer, 2026-12-04), each in the closures
# of ftnefenr and ftenfenr (no entry or entry/exit; full employment, no tax
# replacement): <shock>_<closure>
SHOCKS = {
    "prod": ("Productivity of the non-oligopoly sectors in MOR +2 %",
             ('shock aoall(NOLI_SECT,"MOR") = uniform 2;',)),
    "endow": ("Capital endowment of MOR +5 %",
              ('shock qo("Capital","MOR") = 5;',)),
    "exptax": ("Export tax power on manufactures from MOR into EU +2 %",
               ('shock txs(MNFC_COMM,"MOR","EU") = uniform 2;',)),
}  # fmt: skip
CLOSURES = ("nefenr", "enfenr")  # the closure of ft<closure>.exp
OTHER = tuple(f"{k}_{c}" for k in SHOCKS for c in CLOSURES)
EXPERIMENTS = FTA + MULTI + OTHER  # gtapcour.exp is ftenfenr.exp
RATE = {"ft": -1.00, "ml": -0.30}  # change of the tariff RATE, as RunGTAP's rate%
FTA_CELLS = ("EU", "MOR")  # tms(MNFC_COMM, source, destination)


def _q(*names: str) -> str:
    """Element names in quotes: GEMSIM reads an unquoted name as a set."""
    return ",".join(f'"{n}"' for n in names)


def _lines(root: Path, name: str) -> list[str]:
    return (root / MODEL / name).read_bytes().decode("ascii").split(EOL)


def power_change(root: Path, rate: float) -> np.ndarray:
    """tms(i,r,s) in percent for a change ``rate`` of the tariff rate (-1 = elimination)."""
    base = read_har(root / DATASET / "basedata.har", ["VIMS", "VIWS"])
    vims = np.asarray(base["VIMS"].array, dtype=float)
    viws = np.asarray(base["VIWS"].array, dtype=float)
    t = np.divide(vims, viws, out=np.ones_like(vims), where=viws > 0) - 1.0
    return 100.0 * ((1.0 + (1.0 + rate) * t) / (1.0 + t) - 1.0)


def _sets(root: Path) -> dict[str, list[str]]:
    har = read_har(root / DATASET / "sets.har", ["H1", "H2"])
    return {"REG": [str(e).strip() for e in har["H1"].array],
            "TRAD_COMM": [str(e).strip() for e in har["H2"].array]}  # fmt: skip


def _mnfc(root: Path) -> list[str]:
    """MNFC_COMM, from cmfstart's xset line."""
    text = "\n".join(_lines(root, "cmfstart"))
    m = re.search(r"xset MNFC_COMM\s*#[^#]*#\s*\(([^)]*)\)", text, re.IGNORECASE)
    assert m, "cmfstart has no xset MNFC_COMM"
    return [e.strip() for e in m.group(1).split(",")]


def _cells(root: Path, exp: str) -> list[str]:
    """The explicit tms shock lines that replace the .exp's ``rate% ... from file`` line."""
    x = power_change(root, RATE[exp[:2]])
    sets = _sets(root)
    reg, com = sets["REG"], sets["TRAD_COMM"]
    if exp in FTA:
        pairs = [(i, *FTA_CELLS) for i in _mnfc(root)]
    else:
        pairs = [(i, r, s) for i in com for r in reg for s in reg]
    return [f"shock tms({_q(*p)}) = {float(x[com.index(p[0]), reg.index(p[1]), reg.index(p[2])])!r};"
            for p in pairs]  # fmt: skip


def cmf_text(exp: str, *, root: Path = DATA_ROOT) -> str:
    """One .cmf, with the package's CRLF line ends."""
    if exp in OTHER:
        return _other_text(exp, root=root)
    src = _lines(root, f"{exp}.exp")
    low = [ln.strip().lower() for ln in src]
    start = next(i for i, ln in enumerate(low) if ln == "exogenous")
    end = next(i for i, ln in enumerate(low) if ln.startswith("rest endogenous"))
    desc = src[
        next(i for i, ln in enumerate(low) if ln.startswith("verbal description")) + 1
    ]
    out = [f"! {exp}.cmf: GTAPCOUR (IRTSPROF), written by data/gtapcour_shocks/tools/make_cmf.py",
           f"! from {exp}.exp of RunGTAP 3.75; Gragg 20-40-60 for every run", "",
           "auxiliary files = gtapcour;", *METHOD, *SETTINGS, ""]  # fmt: skip
    out += [f"file {k} = {v};" for k, v in FILES.items()]
    out += ["", *_lines(root, "cmfstart"), ""]
    out += src[start : end + 1]  # the closure, line for line
    for ln in src[end + 1 :]:
        s = ln.strip()
        if re.match(
            r"shock tms\((MNFC_COMM,\"EU\",\"MOR\"|TRAD_COMM,REG,REG)\)",
            s,
            re.IGNORECASE,
        ):
            out += [f"! {s}", *_cells(root, exp)]  # the sugar, then its explicit cells
        elif s.lower() == "nagrcostshare":
            out.append(
                f"! {s}   (a bare line in the .exp, continuing the comment above)"
            )
        else:
            out.append(ln)
    while out[-1].strip() == "":
        out.pop()
    out += [
        "",
        f"verbal description = {desc.strip()}",
        "",
        "updated file gtapdata = <cmf>_data.har;",
        "",
    ]
    return EOL.join(out)


def _other_text(exp: str, *, root: Path = DATA_ROOT) -> str:
    """A shock of SHOCKS in the closure of ft<closure>.exp, no tariff shock."""
    shock, closure = exp.split("_")
    desc, lines = SHOCKS[shock]
    src = _lines(root, f"ft{closure}.exp")
    low = [ln.strip().lower() for ln in src]
    start = next(i for i, ln in enumerate(low) if ln == "exogenous")
    end = next(i for i, ln in enumerate(low) if ln.startswith("rest endogenous"))
    out = [f"! {exp}.cmf: GTAPCOUR (IRTSPROF), written by data/gtapcour_shocks/tools/make_cmf.py",
           f"! the closure of ft{closure}.exp of RunGTAP 3.75, shock {shock}; Gragg 20-40-60", "",
           "auxiliary files = gtapcour;", *METHOD, *SETTINGS, ""]  # fmt: skip
    out += [f"file {k} = {v};" for k, v in FILES.items()]
    out += ["", *_lines(root, "cmfstart"), ""]
    out += src[start : end + 1]
    out += ["", *lines, "", f"verbal description = {desc};", "",
            "updated file gtapdata = <cmf>_data.har;", ""]  # fmt: skip
    return EOL.join(out)


def cmf_path(exp: str, *, root: Path = DATA_ROOT) -> Path:
    return root / CMF_DIR / f"{exp}.cmf"


def files(root: Path = DATA_ROOT) -> dict[Path, bytes]:
    return {
        cmf_path(e, root=root): cmf_text(e, root=root).encode("ascii")
        for e in EXPERIMENTS
    }


def compare_shk(shk: Path, root: Path = DATA_ROOT) -> float:
    """Largest difference with RunGTAP's tms.shk (``rate% -100`` on every cell, destination MOR first)."""
    rows = []
    for ln in shk.read_text().replace("\r", "").split("\n"):
        if m := re.match(r"^\s*(\S+)\s+(\S+)\s+(\S+)\s*!\s*%1=", ln):
            rows.append([float(g) for g in m.groups()])
    sets = _sets(root)
    n_i, n_r = len(sets["TRAD_COMM"]), len(sets["REG"])
    theirs = (
        np.array(rows).reshape(n_r, n_i, n_r).transpose(1, 2, 0)
    )  # (i, source, destination)
    return float(np.abs(theirs - power_change(root, RATE["ft"])).max())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare, write nothing")
    ap.add_argument(
        "--compare-shk",
        type=Path,
        help="print the largest difference with this tms.shk",
    )
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = ap.parse_args(argv)
    if args.compare_shk:
        print(
            f"max |tms.shk - computed| = {compare_shk(args.compare_shk, args.data_root):.3e}"
        )
        return 0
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
