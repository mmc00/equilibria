"""Write the 24 .cmf files of the ``horridge-shocks`` group (MAR-274).

4 shocks x 2 closures x 3 datasets. Each file is Horridge's ``fixcap.cmf`` or
``mobcap.cmf`` (data/horridge_simple) with only three things changed: the INFILE
name, the shock with its verbal description, and, on the big datasets,
``start with mmnz`` (sizetest/simpleh.cmf uses 4000000). Method, steps, exogenous
list and swaps are Horridge's own lines, read from those two files.

    uv run python data/horridge_shocks/tools/make_cmf.py          # write
    uv run python data/horridge_shocks/tools/make_cmf.py --check  # compare
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

CLOSURES = ("fixcap", "mobcap")
MMNZ = "start with mmnz = 4000000;"
# dataset folder -> its HAR file and the sectors the shocks hit (S = afac's industry,
# C = pfimp's commodity, X = fqexp's commodity); sector names differ per dataset
DATASETS = {
    "horridge_simple": {"har": "simdata.har", "S": "srv", "C": "mnf", "X": "agr", "mmnz": False},
    "horridge_simple_d050": {"har": "hugeD050.har", "S": "S1", "C": "S2", "X": "S3", "mmnz": True},
    "horridge_simple_d100": {"har": "hugeD100.har", "S": "S1", "C": "S2", "X": "S3", "mmnz": True},
}  # fmt: skip
# shock -> (verbal description, shock line with {S} {C} {X} of the dataset)
SHOCKS = {
    # element names in quotes: GEMSIM reads an unquoted name as a set
    "prod": ("Improvement in labor productivity", 'shock afac("Labor", "{S}") = -10;'),
    "pfimp": ("Rise in the foreign price of imports", 'shock pfimp("{C}") = 10;'),
    "fqexp": ("Right shift in export demand", 'shock fqexp("{X}") = 10;'),
    "ftot": ("Rise in government spending relative to GDP", 'shock ftot("Gov") = 5;'),
}
# the big datasets replace two shocks: prod is the shock of Horridge and Pearson's
# sizetest (CoPS G-214, Table 7, sizetest/simpleh.cmf); ftot is 0.5, as government
# spends 1.3 to 1.9 times GDP in those data and GEMSIM finds no solution with 5
BIG = {
    "prod": (
        "Improvement in labor productivity (Horridge sizetest)",
        'shock afac("Labor", IND) = uniform -2;',
    ),
    "ftot": ("Rise in government spending relative to GDP", 'shock ftot("Gov") = 0.5;'),
}
SHOCKS_OF = {
    "horridge_simple": SHOCKS,
    "horridge_simple_d050": {**SHOCKS, **BIG},
    "horridge_simple_d100": {**SHOCKS, **BIG},
}
VERBAL_CLOSURE = {"fixcap": "fixed industry capital", "mobcap": "mobile capital"}


def cmf_bytes(
    dataset: str, shock: str, closure: str, *, root: Path = DATA_ROOT
) -> bytes:
    """One .cmf, with the CRLF line ends of Horridge's templates."""
    d = DATASETS[dataset]
    template = (
        (root / "horridge_simple" / f"{closure}.cmf").read_bytes().decode("ascii")
    )
    lines = template.split("\r\n")
    head = lines[
        : next(i for i, ln in enumerate(lines) if ln.startswith("Verbal Description"))
    ]
    out = []
    for ln in head:
        if ln.startswith("File INFILE"):
            ln = f"File INFILE = {d['har']};"
        out.append(ln)
        if d["mmnz"] and re.match(r"steps\s*=", ln):
            out.append(MMNZ)
    text, shock_line = SHOCKS_OF[dataset][shock]
    out += [f"Verbal Description = {text}: {VERBAL_CLOSURE[closure]};",
            shock_line.format(**d), ""]  # fmt: skip
    return "\r\n".join(out).encode("ascii")


def files(root: Path = DATA_ROOT) -> dict[Path, bytes]:
    return {
        root / ds / f"{shock}_{closure}.cmf": cmf_bytes(ds, shock, closure, root=root)
        for ds in DATASETS for shock in SHOCKS for closure in CLOSURES
    }  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--check", action="store_true", help="compare, write nothing")
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    args = ap.parse_args(argv)
    bad = 0
    for path, data in files(args.data_root).items():
        if args.check:
            if not path.exists() or path.read_bytes() != data:
                print(f"differs: {path}", file=sys.stderr)
                bad += 1
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
