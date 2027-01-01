"""The CDE parameters of GTAP 11 that gtapSamV6.gms carries as two tables, as one file.

    python cde_table.py ../gams/gtapSamV6.gms cde.csv

``subp`` (substitution) and ``incp`` (expansion) by product and region, with the digits of
the program.
"""

import csv
import re
import sys


def table(lines: list[str], name: str) -> dict[tuple[str, str], str]:
    start = next(
        i for i, s in enumerate(lines) if re.match(rf"\s*table {name}\(", s, re.I)
    )
    rows = [s for s in lines[start + 1 :] if s.strip()]
    regions = rows[0].split()
    out: dict[tuple[str, str], str] = {}
    for line in rows[1:]:
        if line.strip() == ";":
            return out
        good, *values = line.split()
        assert len(values) == len(regions), good
        for region, value in zip(regions, values, strict=True):
            out[good[2:-2].lower(), region] = value  # c-PDR_i -> pdr
    raise ValueError(f"table {name} has no end")


def main(source: str, target: str) -> None:
    with open(source, encoding="latin-1") as f:
        lines = f.read().splitlines()
    subp, incp = table(lines, "subp"), table(lines, "incp")
    assert subp.keys() == incp.keys()
    with open(target, "w", newline="", encoding="utf-8") as f:
        out = csv.writer(f, lineterminator="\n")
        out.writerow(["product", "region", "subp", "incp"])
        for key in subp:
            out.writerow([*key, subp[key], incp[key]])


if __name__ == "__main__":
    main(*sys.argv[1:])
