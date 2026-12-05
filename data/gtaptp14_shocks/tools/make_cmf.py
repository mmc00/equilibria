"""Write the .cmf files of the GTAPTP14 GEMSIM references (MAR-274).

Two shocks, each with two methods, in ``data/gtaptp14_shocks/cmf/gtaptp14_3x2/<shock>_<method>.cmf``:

- ``freetrad``: FREETRAD.EXP of RunGTAP 3.75's TP14 version (Francois, free trade
  with monopolistic competition and IRTS): its closure, and the shocks of
  FRTRADE.SHF (``tms`` and ``txs`` from the files tms.shk and txs.shk);
- ``numeraire``: the shock of the package's gtap.exp, ``pfactwld = uniform 10``,
  in the closure of freetrad.exp. gtap.exp's own closure is the standard GTAP one
  and names variables this TAB does not have (ams, atm, atf, aosec, aoall, au,
  dppriv, tp, ...), so GEMSIM would stop on it; the closure of freetrad.exp has
  pfactwld exogenous (the numeraire) and is the one RunGTAP runs for this version.

gtaptp14.exp is freetrad.exp with another verbal description and a comment that
records cmfstart: same closure, same shocks, so it has no .cmf of its own.

Each .cmf is built from the package's files in data/gtaptp14/gempack_rungtap375_tp14:

- the file statements for the three files gtaptp14.tab reads (GTAPSETS, GTAPDATA,
  GTAPPARM; its IRTS_DATA and MARKUP_ON text files sit inside block comments of the
  TAB and are not read), then ``cmfstart`` as it is;
- the method, twice per shock (``<shock>_gragg``: Gragg 20-40-60; ``<shock>_euler``:
  Euler 100-200-300, both extrapolated) instead of the .exp's Euler 3-5-7 with
  automatic accuracy and subintervals (maintainer, 2026-12-04: Gragg 20-40-60 as for
  every run, plus Euler because the TAB and version.txt recommend it for this model);
- the closure, from ``Exogenous`` to ``Rest Endogenous ;``, line for line from the .exp;
- the shocks. freetrad keeps the .exp's two native statements,
  ``Shock tms(TRAD_COMM,REG,REG) = select from file tms.shk;`` (and txs), and the
  job copies tms.shk and txs.shk next to the .cmf. They are not turned into explicit
  cells: GEMSIM reads those files itself, and equilibria's HAR reader cannot read this
  version's data to compute them. The numbers in the files are RunGTAP's (single
  precision, so a zero shows as 2.4e-05).

Settings besides cmfstart's (iz1 = no, nds, no extrapolation accuracy file, cpu): the
ones the GTAP 6.2 .cmf files carry, harwell parameter = 0.1, nrp = yes and
check-on-read all = no.

    uv run python data/gtaptp14_shocks/tools/make_cmf.py          # write
    uv run python data/gtaptp14_shocks/tools/make_cmf.py --check  # compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

MODEL = "gtaptp14/gempack_rungtap375_tp14"  # the package, under the data root
DATASET = "gtaptp14/gtaptp14_3x2"  # the data, under the data root
CMF_DIR = (
    "gtaptp14_shocks/cmf/gtaptp14_3x2"  # where the .cmf files go, under the data root
)
EOL = "\r\n"  # the package's line ends

# logical file of gtaptp14.tab -> its file in the dataset folder
FILES = {"gtapsets": "sets.har", "gtapdata": "basedata.har", "gtapparm": "default.prm"}
# every experiment twice (maintainer, 2026-12-04): Gragg 20-40-60 as every other
# reference, and Euler, which version.txt and the TAB recommend for this model
# ("Gragg is not recommended"; extrapolation may give nonsense with IRTS). Euler
# 100-200-300, extrapolated, instead of the .exp's 3-5-7, too coarse for a reference.
METHODS = {"gragg": ("20 40 60", "20-40-60"), "euler": ("100 200 300", "100-200-300")}
SETTINGS = ("harwell parameter = 0.1;", "nrp = yes;  ! Don't reuse pivots.",
            "check-on-read all = no;")  # fmt: skip
# the native shock statements of freetrad.exp (FRTRADE.SHF) read these two files
SHOCK_FILES = ("tms.shk", "txs.shk")
NUMERAIRE = "Shock pfactwld = uniform 10;"  # gtap.exp's shock
SHOCKS = ("freetrad", "numeraire")
EXPERIMENTS = tuple(f"{e}_{m}" for e in SHOCKS for m in METHODS)  # <shock>_<method>


def _lines(root: Path, name: str) -> list[str]:
    return (root / MODEL / name).read_bytes().decode("ascii").split(EOL)


def _closure(src: list[str]) -> tuple[list[str], list[str]]:
    """The .exp's lines ``Exogenous`` .. ``Rest Endogenous ;``, and the lines after."""
    low = [ln.strip().lower() for ln in src]
    start = next(i for i, ln in enumerate(low) if ln == "exogenous")
    end = next(i for i, ln in enumerate(low) if ln.startswith("rest endogenous"))
    return src[start : end + 1], src[end + 1 :]


def cmf_text(exp: str, *, root: Path = DATA_ROOT) -> str:
    """One .cmf, with the package's CRLF line ends."""
    shock, method = exp.rsplit("_", 1)
    steps = METHODS[method][0]
    src = _lines(root, "freetrad.exp")
    closure, after = _closure(src)
    if shock == "freetrad":
        desc = src[
            next(
                i
                for i, ln in enumerate(src)
                if ln.lower().startswith("verbal description")
            )
            + 1
        ]
        head = (
            f"! {exp}.cmf: GTAPTP14, written by data/gtaptp14_shocks/tools/make_cmf.py\r\n! from freetrad.exp of RunGTAP 3.75 (TP14); "
            + f"{method} {steps}"
        )
        tail = after  # the .exp's two shock statements, with their comments
        while tail and tail[-1].strip() == "":
            tail = tail[:-1]
        desc = desc.strip().rstrip(";")
    elif shock == "numeraire":
        desc = "Numeraire shock (pfactwld +10 %) in the closure of freetrad.exp"
        head = (f"! {exp}.cmf: GTAPTP14, written by data/gtaptp14_shocks/tools/make_cmf.py\r\n"
                "! the closure of freetrad.exp of RunGTAP 3.75 (TP14), the shock of gtap.exp; " + f"{method} {steps}")  # fmt: skip
        tail = ["!", "! the numeraire shock of gtap.exp", "!", NUMERAIRE]
    else:
        raise KeyError(exp)
    out = [
        *head.split(EOL),
        "",
        "auxiliary files = gtaptp14;",
        f"method = {method};",
        f"steps = {steps};",
        *SETTINGS,
        "",
    ]
    out += [f"file {k} = {v};" for k, v in FILES.items()]
    out += ["", *_lines(root, "cmfstart"), ""]
    out += [*closure, *tail]
    out += [
        "",
        f"verbal description = {desc};",
        "",
        "updated file gtapdata = <cmf>_data.har;",
        "",
    ]
    return EOL.join(out)


def cmf_path(exp: str, *, root: Path = DATA_ROOT) -> Path:
    return root / CMF_DIR / f"{exp}.cmf"


def files(root: Path = DATA_ROOT) -> dict[Path, bytes]:
    return {
        cmf_path(e, root=root): cmf_text(e, root=root).encode("ascii")
        for e in EXPERIMENTS
    }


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
