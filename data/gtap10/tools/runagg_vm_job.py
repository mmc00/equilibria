"""One GTAP 10A aggregation on the Windows VM, with GTAPAgg2's batch tool (MAR-326).

The VM has GTAP10A_GTAP_AY.pkg unzipped in ``C:\\gtap10`` (``--root``) and the
public GTAPAgg2 licence, so ``runagg.bat 2014 AUTO`` aggregates without the GUI.
This writes the size's ``maphar.dat`` (``make_maphar.py`` from
``data/gtap10/gtap10_<size>.agg`` and the package's 2014 ``sets.har``), copies it
to ``<root>\\work\\run``, runs ``runagg.bat 2014 AUTO`` there, and copies back the
GTAP 6 files of ``output\\`` and the GTAP 7 files of ``output\\GTAPv7\\`` with
the console (``run.txt``). It fails, and writes nothing to ``--out``, when the
console has no "Finished OK" or any expected file did not come back.

    uv run python data/gtap10/tools/runagg_vm_job.py --size 3x3 \
        --host Administrator@192.168.88.59 --out ~/datos/gtap10_aggs/out/3x3
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import build_bases
import make_maphar

GTAP10 = Path(__file__).resolve().parents[1]
PKG_SETS = Path.home() / "datos" / "gtap10_aggs" / "pkg_2014" / "sets.har"
V6_OUT = (*build_bases.V6_FILES, "default.prm")


def _ssh(host: str, script: str) -> int:
    return subprocess.run(["ssh", "-o", "BatchMode=yes", host, script]).returncode


def _put(files: list[Path], host: str, dest: str) -> None:
    subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", *map(str, files), f"{host}:{dest}"],
        check=True,
    )


def _get(
    host: str, rel: str, dst: Path, root: str = "C:/gtap10/work/run/output"
) -> bool:
    r = subprocess.run(
        ["scp", "-q", "-o", "BatchMode=yes", f"{host}:{root}/{rel}", str(dst)]
    )
    return r.returncode == 0


def _maphar(agg: Path, sets: Path, out: Path) -> None:
    make_maphar.main([str(agg), str(sets), str(out)])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--size", required=True, help="e.g. 3x3; data/gtap10/gtap10_<size>.agg"
    )
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--root", default="C:\\gtap10", help="GTAP 10A package on the VM")
    ap.add_argument(
        "--sets", type=Path, default=PKG_SETS, help="the package's 2014 sets.har"
    )
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    run = f"{a.root}\\work\\run"
    with tempfile.TemporaryDirectory() as tmp:
        t = Path(tmp)
        _maphar(GTAP10 / f"gtap10_{a.size}.agg", a.sets, t / "maphar.dat")
        _put([t / "maphar.dat"], a.host, run.replace("\\", "/") + "/")
        _ssh(a.host, f"cd '{run}'; cmd /c 'runagg.bat 2014 AUTO > run.txt 2>&1'")
        (t / "out" / "GTAPv7").mkdir(parents=True)
        wanted = ["run.txt", *V6_OUT, *(f"GTAPv7/{f}" for f in build_bases.V7_FILES)]
        # runagg.bat empties output\ first, so its console sits one level up
        top = run.replace("\\", "/")
        missing = [
            f
            for f in wanted
            if not _get(
                a.host, f, t / "out" / f, **({"root": top} if f == "run.txt" else {})
            )
        ]
        console = (
            (t / "out" / "run.txt").read_text(errors="replace")
            if "run.txt" not in missing
            else ""
        )
        if "Finished OK" not in console:
            print(
                f"FAILED {a.size}: runagg did not finish OK (see run.txt on the VM)",
                file=sys.stderr,
            )
            return 1
        if missing:
            print(
                f"FAILED {a.size}: no {', '.join(missing)} from the VM", file=sys.stderr
            )
            return 1
        a.out.mkdir(parents=True, exist_ok=True)
        shutil.copytree(t / "out", a.out, dirs_exist_ok=True)
    print(f"OK runagg {a.size} -> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
