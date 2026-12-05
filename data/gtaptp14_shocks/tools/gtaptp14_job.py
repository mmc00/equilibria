"""One GEMSIM job of GTAPTP14 on one gtaptp14 dataset (MAR-274).

tablo -sti gtaptp14.sti (gtaptp14.tab condensed by the package's gtaptp14.sti of
data/gtaptp14/gempack_rungtap375_tp14, its ``wfp`` answer turned into ``pgs`` so
tablo writes GEMSIM files and no Fortran compiler is needed), gemsim -cmf
<experiment>.cmf (from data/gtaptp14_shocks/cmf/<dataset>/), and sltoht on the
solution into sl4dump.har. The work folder also gets tms.shk and txs.shk, the shock
files the freetrad .cmf reads (``select from file``). The result folder keeps
run.cmf, solution.sl4, updated.har (the updated basedata) and sl4dump.har, with the
three consoles and tablo.sti (the stored input tablo ran). It uses the helpers of
data/gtap7/gempack/tools without changing them (editing that folder would make
every GEMPACK record stale).

make_levels_tab.patch_sti does not fit this stored input: it finds its lines by
the comments GTAP 7's .sti carries, and gtaptp14.sti has other comments, so it
raises TabPatchError. The sti answers tablo's questions by position and already
names its files gtaptp14, so two things change (gemsim_sti below): the one live
``wfp`` line becomes ``pgs``, and the block of answers that follows it,

    cdm / e / 500000 / n / n   (change default values: MMNZ = MMNZ1 = 500000)

is dropped, because those answers size the Fortran program that GEMSIM does not
build and the other .sti files of this repo (GTAP 6, 7, GTAPCOUR) have no such
block. If tablo stops at a question in tablo_console.txt, run the job again with
``--keep-cdm`` (the block stays) and say which of the two worked.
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

DATA_FILES = ("sets.har", "default.prm", "basedata.har")  # what the .cmf names
SHOCK_FILES = (
    "tms.shk",
    "txs.shk",
)  # what the freetrad .cmf reads, from the model folder
CDM_BLOCK = ["cdm", "e", "500000", "n", "n"]  # the answers after wfp of gtaptp14.sti


def gemsim_sti(sti: Path, keep_cdm: bool = False) -> bytes:
    """The package's gtaptp14.sti, writing GEMSIM files (pgs) instead of a Fortran program."""
    lines = sti.read_bytes().decode("ascii").replace("\r\n", "\n").split("\n")
    live = [(i, ln.split("!")[0].strip().lower()) for i, ln in enumerate(lines)]
    wfp = [i for i, a in live if a == "wfp"]
    if len(wfp) != 1:
        raise gj.JobError(f"expected one 'wfp' line in {sti.name}, found {len(wfp)}")
    if not keep_cdm:
        answers = [(i, a) for i, a in live if a and i > wfp[0]]
        if [a for _, a in answers[: len(CDM_BLOCK)]] != CDM_BLOCK:
            raise gj.JobError(
                f"{sti.name}: the answers after 'wfp' are not {CDM_BLOCK}"
            )
        first, last = answers[0][0], answers[len(CDM_BLOCK) - 1][0]
        del lines[first : last + 1]  # the cdm block and the comments inside it
        wfp = [
            i
            for i, a in [
                (i, ln.split("!")[0].strip().lower()) for i, ln in enumerate(lines)
            ]
            if a == "wfp"
        ]
    lines[wfp[0]] = "pgs ! Prepare output for GEMSIM"
    return "\r\n".join(lines).encode("ascii")


def run_job(args: argparse.Namespace) -> int:
    out: Path = args.out.resolve()
    exp = args.experiment
    cmf = args.cmf_dir / f"{exp}.cmf"
    wd = gj._fresh(gj._work(args) / "gtaptp14_shocks" / args.data_dir.name / exp)
    shutil.copy2(args.model_dir / "gtaptp14.tab", wd / "gtaptp14.tab")
    (wd / "gtaptp14.sti").write_bytes(
        gemsim_sti(args.model_dir / "gtaptp14.sti", keep_cdm=args.keep_cdm)
    )
    for f in DATA_FILES:
        shutil.copy2(args.data_dir / f, wd / f)
    for f in SHOCK_FILES:
        shutil.copy2(args.model_dir / f, wd / f)
    shutil.copy2(cmf, wd / cmf.name)
    tablo_console = out / "tablo_console.txt"
    rc = gj.run_retry(
        [str(args.tablo), "-sti", "gtaptp14.sti"], wd, tablo_console, note_dir=out
    )
    if rc != 0 or not (wd / "gtaptp14.gss").exists():
        print(
            f"FAILED {exp}: tablo rc={rc} (see {tablo_console.name})", file=sys.stderr
        )
        return 1
    console = out / "gemsim_console.txt"
    rc = gj.run_retry([str(args.gemsim), "-cmf", cmf.name], wd, console, note_dir=out)
    # the .cmf says: updated file gtapdata = <cmf>_data.har
    sl4, upd = wd / f"{exp}.sl4", wd / f"{exp}_data.har"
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
    gj._collect(out, [(wd / cmf.name, "run.cmf"), (sl4, "solution.sl4"),
                      (upd, "updated.har"), (wd / "sl4dump.har", "sl4dump.har"), (wd / "gtaptp14.sti", "tablo.sti")])  # fmt: skip
    shutil.rmtree(wd, ignore_errors=True)
    print(f"OK gtaptp14-shocks {args.data_dir.name} {exp}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--experiment", required=True, help="e.g. ftenfenr")
    ap.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="holds gtaptp14.tab, gtaptp14.sti, tms.shk, txs.shk",
    )
    ap.add_argument(
        "--data-dir", type=Path, required=True, help="the gtaptp14 dataset folder"
    )
    ap.add_argument(
        "--cmf-dir", type=Path, required=True, help="holds <experiment>.cmf"
    )
    for exe in ("--tablo", "--gemsim", "--sltoht"):
        ap.add_argument(exe, type=Path, required=True)
    ap.add_argument("--keep-cdm", action="store_true",
                    help="keep the cdm answers after pgs (see the docstring)")  # fmt: skip
    common(ap)
    try:
        return run_job(ap.parse_args(argv))
    except gj.JobError as err:
        print(f"FAILED: {err}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
