"""Record Horridge's SIMPLE with four shocks, two closures and three datasets (MAR-274).

Runs on the Windows machine with GEMPACK (tablo, gemsim, sltoht in C:\\GP): 24
GEMSIM jobs, each recorded by ``write_source.py`` into
``<dataset folder>/gemsim_<shock>_<closure>/``. The shocks are prod, pfimp, fqexp
and ftot, the closures fixcap and mobcap, the datasets ``horridge_simple`` (5
sectors) and ``horridge_simple_d050`` / ``horridge_simple_d100`` (50 and 100).
make_cmf.py writes the .cmf files; shocks_job.py solves one job.

This folder is separate from data/gtap7/gempack/tools on purpose: every GEMPACK
record hashes that one, and a change there would make them all stale.

    uv run python data/horridge_shocks/tools/regenerate.py --gp-release 11.3.004 --dry-run
    uv run python data/horridge_shocks/tools/regenerate.py --gp-release 11.3.004 `
        --datasets horridge_simple --only gemsim_ftot_fixcap
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import sys
from pathlib import Path, PurePath, PureWindowsPath

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
sys.path.insert(0, str(TOOLS.parents[1] / "gtap7" / "gempack" / "tools"))
import make_cmf  # noqa: E402
import regenerate_paper as rp  # noqa: E402

MODEL_FOLDER = "horridge_shocks"  # the tools folder every new record hashes
EXES = {"tablo.exe": "gp", "gemsim.exe": "gp", "sltoht.exe": "gp"}


def jobs(
    *,
    root: Path = DATA_ROOT,
    work: Path | None = None,
    gp: PurePath = PureWindowsPath(r"C:\GP"),
) -> list[rp.Job]:
    """The 24 jobs: dataset, then shock, then closure."""
    p = rp.Paths(
        root, (work or rp._default_work()).resolve(), PureWindowsPath("C:/"), gp
    )
    out = []
    for ds, spec in make_cmf.DATASETS.items():
        model = root / ds
        for shock in make_cmf.SHOCKS:
            for closure in make_cmf.CLOSURES:
                exp = f"{shock}_{closure}"
                out.append(rp.Job(
                    group="horridge-shocks", name=f"gemsim_{exp}", model=ds, dataset=ds,
                    folder=model / f"gemsim_{exp}", tool="gemsim", script="shocks_job.py",
                    args=("--experiment", exp, "--model-dir", str(model), "--har", spec["har"],
                          *(a for e in EXES for a in (f"--{e.removesuffix('.exe')}", str(p.exe(e))))),
                    data_dir=model, variant={"experiment": exp},
                    externals={e: p.exe(e) for e in EXES}, external_release=EXES,
                    solver="gemsim", needs=(model,), work=p.work,
                ))  # fmt: skip
    return out


def job_command(job: rp.Job, *, gp_release: str, root: Path = DATA_ROOT) -> list[str]:
    """write_source.py recording shocks_job.py for one job; its model is this folder."""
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
        help="run only this folder name (e.g. gemsim_ftot_fixcap); repeatable",
    )
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--data-root", type=Path, default=DATA_ROOT)
    ap.add_argument(
        "--work",
        type=Path,
        default=None,
        help="scratch where programs run (never under data/)",
    )
    ap.add_argument("--gp", type=Path, default=PureWindowsPath(r"C:\GP"))
    ap.add_argument("--dry-run", action="store_true", help="print the commands only")
    args = ap.parse_args(argv)  # fmt: skip

    root = args.data_root.resolve()
    work = (args.work or rp._default_work()).resolve()
    if work.is_relative_to(DATA_ROOT) or work.is_relative_to(root):
        print(
            f"--work {work} is under data/: programs never run there", file=sys.stderr
        )
        return 2
    every = jobs(root=root, work=work, gp=args.gp)
    if args.datasets is not None:
        every = [j for j in every if j.dataset in args.datasets]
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
            print(f"{head}: its dataset folder is not recorded; skipped")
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
