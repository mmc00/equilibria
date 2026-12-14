"""Write the period-2 .cmf files of the GTAPCOUR chains on gtapcour_10x10 (MAR-290 part 4).

Two chains (maintainer, 2026-12-13): period 1 is the FTA run already recorded
in ``data/gtapcour/gtapcour_10x10/gempack_ft<closure>/``; period 2 is the
productivity shock (aoall(NOLI_SECT,"CHN") +2 %) in the same closure, solved on
period 1's ``updated.har``. Each period-2 .cmf is the productivity .cmf of
data/gtapcour_datasets/cmf/ with two changes: its header comment, and
``file gtapdata = updated.har;`` in place of ``basedata.har``.

    uv run python data/gtapcour_periods/tools/make_cmf.py          # write
    uv run python data/gtapcour_periods/tools/make_cmf.py --check  # compare
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

DATASET = "gtapcour_10x10"
CLOSURES = ("enfenr", "nefenr")
CMF_DIR = "gtapcour_periods/cmf"  # <CMF_DIR>/<dataset>/<experiment>.cmf
SOURCE_DIR = "gtapcour_datasets/cmf"  # the single-shock .cmf files
EOL = "\r\n"
BASE_DATA = "file gtapdata = basedata.har;"
PERIOD1_DATA = "file gtapdata = updated.har;"


def experiments() -> tuple[str, ...]:
    return tuple(f"ft{c}_prod" for c in CLOSURES)


def period1(exp: str) -> str:
    """The recorded run whose updated data period 2 starts from: ``ft<closure>``."""
    return exp.removesuffix("_prod")


def cmf_text(exp: str, *, root: Path = DATA_ROOT) -> str:
    closure = period1(exp).removeprefix("ft")
    src = root / SOURCE_DIR / DATASET / f"prod_{closure}.cmf"
    lines = src.read_bytes().decode("ascii").split(EOL)
    if lines.count(BASE_DATA) != 1 or not lines[0].startswith("!"):
        raise ValueError(f"{src}: not a gtapcour_datasets productivity .cmf")
    head = [f"! {exp}.cmf: GTAPCOUR (IRTSPROF) on {DATASET}, period 2 of a chain, "
            "written by data/gtapcour_periods/tools/make_cmf.py",
            f"! prod_{closure}.cmf of data/gtapcour_datasets on the updated data of "
            f"gempack_{period1(exp)} (period 1)"]  # fmt: skip
    body = [PERIOD1_DATA if ln == BASE_DATA else ln for ln in lines[1:]]
    return EOL.join([*head, *body])


def cmf_path(exp: str, *, root: Path = DATA_ROOT) -> Path:
    return root / CMF_DIR / DATASET / f"{exp}.cmf"


def files(root: Path = DATA_ROOT) -> dict[Path, bytes]:
    return {cmf_path(e, root=root): cmf_text(e, root=root).encode("ascii")
            for e in experiments()}  # fmt: skip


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
