"""Write the .cmf files of the GTAP 6.2 GEMSIM references (MAR-274).

5 shocks x 2 closures x 3 datasets = 30 files, in ``data/gtap6_shocks/cmf/<dataset>/
<shock>_<closure>.cmf``. Each is the package's ``init.cmf``
(data/gtap6/gempack_purdue62) with these changes only:

- the three data files point to the dataset's ``sets.har``, ``default.prm`` and
  ``basedata.har``;
- ``method = gragg; steps = 2 4 6;`` instead of Euler 2 (the homogeneity test is
  linear, the other shocks are not; the SIMPLE references used Gragg too);
- the nine variables ``gtap.sti`` omits (atall avaall tf tfd tfm tgd tgm tpd tpm)
  are exogenous, and the endogenous list is ``rest endogenous``: the jobs run
  ``tablo -pgs gtap`` without the .sti, so nothing is omitted or backsolved, and
  this is the same closure (an omitted variable is an exogenous one at zero);
- ``unemp`` adds one swap, ``pfactreal`` exogenous and ``qo`` endogenous for one
  region's unskilled labour;
- the shock and the verbal description.

Element names differ between aggregations, so each dataset names its own cells
(``CELLS``); tests/data check them against each dataset's sets.har.

    uv run python data/gtap6_shocks/tools/make_cmf.py          # write
    uv run python data/gtap6_shocks/tools/make_cmf.py --check  # compare
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
MODEL = "gtap6/gempack_purdue62"  # gtap.tab and init.cmf, under the data root
CMF_DIR = "gtap6_shocks/cmf"  # where the .cmf files go, under the data root
EOL = "\r\n"  # init.cmf's line ends

# logical file of gtap.tab -> its file in every gtap6 dataset folder
FILES = {"gtapsets": "sets.har", "gtapparm": "default.prm", "gtapdata": "basedata.har"}
METHOD = ("method = gragg;", "steps = 2 4 6;")
OMITTED = ("atall", "avaall", "tf", "tfd", "tfm", "tgd", "tgm", "tpd", "tpm")

# the cells each shock hits, per dataset; tariff and exptax cells have a nonzero
# base rate (tariff 13-17 %, export tax 4.5-7 %), see tests/data/test_gtap6_shocks_cmf.py
CELLS = {
    "gtap6_3x3": {
        "tariff": ("Food", "EU_28", "ROW"),  # tms(i, source, destination)
        "prod": ("Mnfcs", "USA"),
        "exptax": ("Mnfcs", "USA", "EU_28"),  # txs(i, source, destination)
    },
    "gtap6_10x7": {
        "tariff": ("FoodProc", "EU_28", "JPN"),
        "prod": ("Manuf", "USA"),
        "exptax": ("Manuf", "USA", "EU_28"),
    },
    "gtap6_20x41": {
        "tariff": ("Otherm", "EU_28", "CHN"),
        "prod": ("ElMaEq", "USA"),
        "exptax": ("Chem", "USA", "EU_28"),
    },
}
DATASETS = tuple(CELLS)
CAPITAL = ("Capital", "EU_28")  # the endow shock
UNEMP = ("UnSkLab", "EU_28")  # the unemp closure's labour and region


def _q(*names: str) -> str:
    """Element names in quotes: GEMSIM reads an unquoted name as a set."""
    return ",".join(f'"{n}"' for n in names)


# shock -> (verbal description, shock line, from the dataset's cells)
SHOCKS = {
    "numeraire": lambda c: ("Numeraire: world factor price index +1 percent (homogeneity test of init.cmf)",
                            "shock pfactwld = 1;"),
    "tariff": lambda c: (f"Import tariff power -10 percent on {c['tariff'][0]} from {c['tariff'][1]} into {c['tariff'][2]}",
                         f"shock tms({_q(*c['tariff'])}) = -10;"),
    "prod": lambda c: (f"Output-augmenting technical change +2 percent in {c['prod'][0]} of {c['prod'][1]}",
                       f"shock aoall({_q(*c['prod'])}) = 2;"),
    "endow": lambda c: (f"Capital endowment +5 percent in {CAPITAL[1]}",
                        f"shock qo({_q(*CAPITAL)}) = 5;"),
    "exptax": lambda c: (f"Export subsidy power +2 percent (an export tax cut) on {c['exptax'][0]} from {c['exptax'][1]} to {c['exptax'][2]}",
                         f"shock txs({_q(*c['exptax'])}) = 2;"),
}  # fmt: skip
CLOSURES = ("std", "unemp")
VERBAL_CLOSURE = {
    "std": "standard closure of init.cmf",  # no ';' in these: they end the statement
    "unemp": f"real wage of {UNEMP[0]} fixed in {UNEMP[1]}",
}
SWAP = (
    f"swap pfactreal({_q(*UNEMP)}) = qo({_q(*UNEMP)});"
    f" ! unemp: real wage of {UNEMP[0]} in {UNEMP[1]} exogenous, its employment endogenous"
)


def _init_lines(root: Path) -> list[str]:
    return (root / MODEL / "init.cmf").read_bytes().decode("ascii").split(EOL)


def _block_end(lines: list[str], start: int) -> int:
    """Index of the line that closes the statement opened at ``start`` (its ';')."""
    return next(i for i in range(start, len(lines)) if ";" in lines[i].split("!", 1)[0])


def cmf_text(dataset: str, shock: str, closure: str, *, root: Path = DATA_ROOT) -> str:
    """One .cmf, with init.cmf's CRLF line ends."""
    lines = _init_lines(root)
    out: list[str] = []
    i = 0
    while i < len(lines):
        ln = lines[i]
        low = ln.strip().lower()
        if low.startswith("method ="):
            out.append(METHOD[0] + "   ! init.cmf: euler")
        elif low.startswith("steps ="):
            out.append(METHOD[1] + "   ! init.cmf: 2")
        elif m := re.match(r"file (gtap\w+) = ", low):
            out.append(f"file {m.group(1)} = {FILES[m.group(1)]};")
        elif low == "exogenous":
            end = _block_end(lines, i)
            for body in lines[i:end]:
                m = re.match(r"\s*!\s*(\w+)\s+omitted\s*$", body)
                if m and m.group(1) in OMITTED:
                    body = f"    {m.group(1):<20}! omitted by gtap.sti, exogenous here"
                out.append(body)
            out.append(lines[end])
            i = end
        elif low == "endogenous":
            i = _block_end(lines, i)
            out.append(
                "rest endogenous;  ! init.cmf's list, with what gtap.sti backsolves"
            )
            if closure == "unemp":
                out.append(SWAP)
        elif low.startswith("shock "):
            out.append(SHOCKS[shock](CELLS[dataset])[1])
        elif low.startswith("verbal description"):
            # init.cmf's description runs to the next ';'
            i = _block_end(lines, i)
            text = SHOCKS[shock](CELLS[dataset])[0]
            # one statement: a second ';' would end it
            out.append(f"verbal description  = {text}, {VERBAL_CLOSURE[closure]};")
        else:
            out.append(ln)
        i += 1
    return EOL.join(out)


def cmf_path(dataset: str, shock: str, closure: str, *, root: Path = DATA_ROOT) -> Path:
    return root / CMF_DIR / dataset / f"{shock}_{closure}.cmf"


def files(root: Path = DATA_ROOT) -> dict[Path, bytes]:
    return {
        cmf_path(ds, s, c, root=root): cmf_text(ds, s, c, root=root).encode("ascii")
        for ds in DATASETS for s in SHOCKS for c in CLOSURES
    }  # fmt: skip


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
