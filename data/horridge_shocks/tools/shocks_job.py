"""One GEMSIM job of Horridge's SIMPLE on a given dataset file (MAR-274).

Like ``gemsim_job.py horridge`` (tablo -pgs simple, gemsim -cmf <exp>.cmf, sltoht)
but the dataset file is an argument, so the 50- and 100-sector datasets of the
tpmh0103 sizetest run too. It uses the helpers of data/gtap7/gempack/tools without
changing them (editing that folder would make every GEMPACK record stale).
"""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

GEMPACK_TOOLS = Path(__file__).resolve().parents[2] / "gtap7" / "gempack" / "tools"
sys.path.insert(0, str(GEMPACK_TOOLS))
import gemsim_job as gj  # noqa: E402
from _job_cli import common, releases  # noqa: E402


def run_job(args: argparse.Namespace) -> int:
    out: Path = args.out.resolve()
    exp = args.experiment
    wd = gj._fresh(gj._work(args) / "horridge_shocks" / args.model_dir.name / exp)
    for f in ("simple.tab", args.har, f"{exp}.cmf"):
        shutil.copy2(args.model_dir / f, wd / f)
    tablo_console = out / "tablo_console.txt"
    rc = gj.run_retry(
        [str(args.tablo), "-pgs", "simple"], wd, tablo_console, note_dir=out
    )
    if rc != 0 or not (wd / "simple.gss").exists():
        print(
            f"FAILED {exp}: tablo rc={rc} (see {tablo_console.name})", file=sys.stderr
        )
        return 1
    console = out / "gemsim_console.txt"
    rc = gj.run_retry(
        [str(args.gemsim), "-cmf", f"{exp}.cmf"], wd, console, note_dir=out
    )
    sl4, upd = wd / f"{exp}.sl4", wd / f"{exp}.UPD"  # the .cmf writes <cmf>.UPD
    if not gj.check_release(console, args.expect_release, exp):
        return 1
    if rc != 0 or not gj._normal_end(console) or not (sl4.exists() and upd.exists()):
        print(f"FAILED {exp}: gemsim rc={rc}, normal end={gj._normal_end(console)}",
              file=sys.stderr)  # fmt: skip
        return 1
    dump_console = out / "sltoht_console.txt"
    rc = gj.sltoht_dump(
        sl4, args.sltoht, "sl4dump.har", console=dump_console, note_dir=out
    )
    sltoht_rel = releases(args).get("sltoht.exe", args.expect_release)
    if (
        not gj.check_release(dump_console, sltoht_rel, exp)
        or not (wd / "sl4dump.har").exists()
    ):
        print(f"FAILED {exp}: sltoht rc={rc}", file=sys.stderr)
        return 1
    gj._collect(out, [(wd / f"{exp}.cmf", "run.cmf"), (sl4, "solution.sl4"),
                      (upd, "updated.har"), (wd / "sl4dump.har", "sl4dump.har")])  # fmt: skip
    shutil.rmtree(wd, ignore_errors=True)
    print(f"OK horridge-shocks {args.model_dir.name} {exp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", required=True)
    ap.add_argument("--model-dir", type=Path, required=True)
    ap.add_argument("--har", required=True, help="the dataset file of --model-dir")
    for exe in ("--tablo", "--gemsim", "--sltoht"):
        ap.add_argument(exe, type=Path, required=True)
    common(ap)
    try:
        return run_job(ap.parse_args(argv))
    except gj.JobError as err:
        print(f"FAILED: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
