"""Record GTAPTP14 (RunGTAP 3.75, TP14 version) with 2 shocks x 2 methods on gtaptp14_3x2 (MAR-274).

Runs on the Windows machine with GEMPACK (tablo, gemsim, sltoht in C:\\GP): 4
GEMSIM jobs, each recorded by ``write_source.py`` into
``data/gtaptp14/gtaptp14_3x2/gemsim_<shock>_<method>/`` with the variants
``experiment: <shock>``, ``method: gragg|euler`` and ``steps: 20-40-60|100-200-300``. The model is gtaptp14.tab of
data/gtaptp14/gempack_rungtap375_tp14 (RunGTAP 3.75, TP14: Francois's GTAP 2.2a with
imperfect competition and scale economies), compiled in every job with the package's
gtaptp14.sti (condensed; ``tablo -sti gtaptp14.sti``, its Fortran answer ``wfp``
turned into ``pgs``); make_cmf.py wrote the .cmf files under
data/gtaptp14_shocks/cmf/; gtaptp14_job.py solves one job (no automatic accuracy or
subintervals).

- methods: Gragg 20-40-60 as every reference, and Euler 100-200-300, which the
  package recommends for this model (maintainer, 2026-12-04)

- experiments: freetrad (global free trade with monopolistic competition: the closure
  of FREETRAD.EXP, the shocks of FRTRADE.SHF read from tms.shk and txs.shk) and
  numeraire (pfactwld +10 %, gtap.exp's shock, in the closure of freetrad)
- dataset: gtaptp14_3x2 (3 goods, 2 regions: Japan, ROW)

This folder is separate from data/gtap7/gempack/tools on purpose: every GEMPACK
record hashes that one, and a change there would make them all stale.

Runbook (PowerShell on the Windows VM, in the repo; replace 11.3.004 by the
release tablo/gemsim/sltoht print):

    git fetch origin
    git switch data/gtaptp14-gemsim-refs
    git pull
    uv sync --dev
    # the job list, nothing runs
    uv run python data/gtaptp14_shocks/tools/regenerate.py --gp-release 11.3.004 --dry-run
    # one job first (3x2 should take seconds per job; read its consoles before the
    # other: this model has IRTS and monopolistic competition, and Gragg is not what
    # its authors recommend)
    uv run python data/gtaptp14_shocks/tools/regenerate.py --gp-release 11.3.004 `
        --only gemsim_freetrad_euler
    # then all 4 (a recorded folder is skipped)
    uv run python data/gtaptp14_shocks/tools/regenerate.py --gp-release 11.3.004
    uv run pytest tests/data/test_data_tree.py
    git add data/gtaptp14
    git commit -m "data(gtaptp14): GEMSIM references, 2 shocks at Gragg 20-40-60 and Euler 100-200-300 (MAR-274)"
    git push

If tablo stops at a question of the stored input (read tablo_console.txt in --work),
repeat the first job with ``--keep-cdm``: the sti then keeps the ``cdm`` answers that
follow ``wfp`` (see gtaptp14_job.py). A recorded folder is skipped, so a stopped run
resumes; a failed job leaves no folder and is listed at the end (its consoles are in
--work).
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import shutil
import sys
from pathlib import Path, PurePath, PureWindowsPath

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS.parents[1] / "gtap7" / "gempack" / "tools"))
import regenerate_paper as rp  # noqa: E402


def _sibling(name: str):
    """A module of this folder under a name of its own (other shocks folders have a make_cmf too)."""
    key = f"gtaptp14_shocks_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TOOLS / f"{name}.py")
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


make_cmf = _sibling("make_cmf")

TOOLS_FOLDER = "gtaptp14_shocks"  # hashed as the input "tools" of every record
MODEL_FOLDER = make_cmf.MODEL  # gtaptp14.tab: hashed as the record's model
DATASET = "gtaptp14_3x2"
EXES = {"tablo.exe": "gp", "gemsim.exe": "gp", "sltoht.exe": "gp"}


def jobs(
    *,
    root: Path = DATA_ROOT,
    work: Path | None = None,
    gp: PurePath = PureWindowsPath(r"C:\GP"),
    keep_cdm: bool = False,
) -> list[rp.Job]:
    """The jobs, in make_cmf.EXPERIMENTS order."""
    p = rp.Paths(
        root, (work or rp._default_work()).resolve(), PureWindowsPath("C:/"), gp
    )
    model = root / MODEL_FOLDER
    data = root / make_cmf.DATASET
    cmf_dir = root / make_cmf.CMF_DIR
    return [
        rp.Job(
            group="gtaptp14-shocks", name=f"gemsim_{exp}", model="gtaptp14", dataset=DATASET,
            folder=data / f"gemsim_{exp}", tool="gemsim", script="gtaptp14_job.py",
            args=("--experiment", exp, "--model-dir", str(model), "--data-dir", str(data),
                  "--cmf-dir", str(cmf_dir), *(("--keep-cdm",) if keep_cdm else ()),
                  *(a for e in EXES for a in (f"--{e.removesuffix('.exe')}", str(p.exe(e))))),
            data_dir=data, variant={"experiment": exp.rsplit("_", 1)[0], "method": exp.rsplit("_", 1)[1],
                     "steps": make_cmf.METHODS[exp.rsplit("_", 1)[1]][1]},
            inputs={"tools": root / TOOLS_FOLDER},
            externals={e: p.exe(e) for e in EXES}, external_release=EXES,
            solver="gemsim", needs=(data, model, root / TOOLS_FOLDER), work=p.work,
        )
        for exp in make_cmf.EXPERIMENTS
    ]  # fmt: skip


def job_command(job: rp.Job, *, gp_release: str, root: Path = DATA_ROOT) -> list[str]:
    """write_source.py recording gtaptp14_job.py for one job."""
    py = sys.executable
    return [
        py, str(rp.WRITE_SOURCE),
        "--data-root", str(root),
        "--folder", str(job.folder),
        "--kind", "result", "--model", job.model, "--dataset", job.dataset,
        "--tool", job.tool, "--tool-version", gp_release,
        *rp._variant_args(job.variant),
        "--phases", "shock",
        "--model-file", str(root / MODEL_FOLDER),
        "--data-dir", str(job.data_dir),
        *(a for name, path in job.inputs.items() for a in ("--input", f"{name}={path}")),
        *(a for name, path in job.externals.items()
          for a in ("--external", f"{name}={path}@{gp_release}")),
        "--solver", "gemsim",
        "--notes-from", "retry_note.txt",
        "--",
        py, str(TOOLS / job.script), *job.args,
        "--out", str(job.folder), "--expect-release", gp_release,
        "--work", str(job.work),
        *(a for name in job.external_release for a in ("--release", f"{name}={gp_release}")),
    ]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "--gp-release",
        required=True,
        help="GEMPACK release tablo/gemsim/sltoht print, e.g. 11.3.004",
    )
    ap.add_argument(
        "--only",
        action="append",
        default=[],
        help="run only this folder name (e.g. gemsim_ftenfenr); repeatable",
    )
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument(
        "--work",
        type=Path,
        default=None,
        help="scratch where programs run (never under data/)",
    )
    ap.add_argument("--gp", type=Path, default=PureWindowsPath(r"C:\GP"))
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    ap.add_argument("--keep-cdm", action="store_true",
                    help="tablo keeps the cdm answers after pgs (see gtaptp14_job.py)")  # fmt: skip
    args = ap.parse_args(argv)  # fmt: skip

    root = args.data_root.resolve()
    work = (args.work or rp._default_work()).resolve()
    if work.is_relative_to(DATA_ROOT) or work.is_relative_to(root):
        print(
            f"--work {work} is under data/: programs never run there", file=sys.stderr
        )
        return 2
    every = jobs(root=root, work=work, gp=args.gp, keep_cdm=args.keep_cdm)
    unknown = sorted(set(args.only) - {j.name for j in every})
    if unknown:
        print(f"unknown --only {unknown}; valid: {sorted({j.name for j in every})}",
              file=sys.stderr)  # fmt: skip
        return 2
    selected = [j for j in every if not args.only or j.name in args.only]
    print(f"{len(selected)} job(s)")
    if args.dry_run:
        for j in selected:
            print(shlex.join(job_command(j, gp_release=args.gp_release, root=root)))
        return 0

    stale = sorted(
        p.relative_to(root).as_posix()
        for p, data in make_cmf.files(root).items()
        if not p.exists() or p.read_bytes() != data
    )
    if stale:
        print(
            f"the .cmf files are not what make_cmf.py writes: {stale}", file=sys.stderr
        )
        return 2
    missing = sorted({str(e) for j in selected for e in j.externals.values()
                      if not Path(str(e)).exists()})  # fmt: skip
    if missing:
        print(f"not found: {missing} (pass --gp)", file=sys.stderr)
        return 2
    failed: list[str] = []
    for n, j in enumerate(selected, 1):
        name = j.folder.relative_to(root).as_posix()
        head = f"[{n}/{len(selected)}] {name}"
        if rp._recorded(j.folder):
            print(f"{head}: already recorded, skipped")
            continue
        if not all(rp._recorded(d) for d in j.needs):
            failed.append(name)
            print(
                f"{head}: its dataset, model or tools folder is not recorded; skipped"
            )
            continue
        if j.folder.exists():  # left by a run that died
            shutil.rmtree(j.folder)
        print(f"{head}: running", flush=True)
        rc = rp.run_job(job_command(j, gp_release=args.gp_release, root=root))
        if rc != 0:
            shutil.rmtree(j.folder, ignore_errors=True)
            failed.append(name)
            print(f"{head}: FAILED (exit {rc}), folder removed")
    print(f"\nrecorded {len(selected) - len(failed)}/{len(selected)}")
    for name in failed:
        print(f"  failed: {name}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
