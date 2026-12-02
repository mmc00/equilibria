"""Record GTAP 6.2 with five shocks, two closures and three datasets (MAR-274).

Runs on the Windows machine with GEMPACK (tablo, gemsim, sltoht in C:\\GP): 30
GEMSIM jobs, each recorded by ``write_source.py`` into
``data/gtap6/<dataset>/gemsim_<shock>_<closure>/`` with the variant
``experiment: <shock>_<closure>``. The model is gtap.tab of
data/gtap6/gempack_purdue62 (Purdue GTAP 6.2), compiled in every job with
the package's gtap.sti (condensed; ``tablo -sti gtap.sti``, its Fortran answer
``wfp`` turned into ``pgs``); make_cmf.py wrote the .cmf files under
data/gtap6_shocks/cmf/; gtap6_job.py solves one job (Gragg 2-4-6).

- shocks: numeraire (pfactwld 1), tariff (tms -10), prod (aoall +2), endow
  (qo Capital EU_28 +5), exptax (txs +2); the cells per dataset are in make_cmf.CELLS
- closures: std (init.cmf's), unemp (swap pfactreal = qo for UnSkLab in EU_28)
- datasets: gtap6_3x3, gtap6_10x7, gtap6_20x41

This folder is separate from data/gtap7/gempack/tools on purpose: every GEMPACK
record hashes that one, and a change there would make them all stale.

Runbook (PowerShell on the Windows laptop, in the repo; replace 11.3.004 by the
release tablo/gemsim/sltoht print):

    git fetch origin
    git switch data/gtap6-gemsim-refs
    git pull
    uv sync --dev
    # the job list, nothing runs
    uv run python data/gtap6_shocks/tools/regenerate.py --gp-release 11.3.004 --dry-run
    # one small job first (under 1 minute)
    uv run python data/gtap6_shocks/tools/regenerate.py --gp-release 11.3.004 `
        --datasets gtap6_3x3 --only gemsim_numeraire_std
    # then the small and middle datasets (under 1 min per job each)
    uv run python data/gtap6_shocks/tools/regenerate.py --gp-release 11.3.004 `
        --datasets gtap6_3x3 gtap6_10x7
    # then 20x41 (condensed, Gragg 2-4-6: expect 5 to 15 min per job, 1 to 2 hours for 10)
    uv run python data/gtap6_shocks/tools/regenerate.py --gp-release 11.3.004 `
        --datasets gtap6_20x41
    uv run pytest tests/data/test_data_tree.py
    git add data/gtap6
    git commit -m "data(gtap6): GEMSIM references, 5 shocks x 2 closures x 3 datasets (MAR-274)"
    git push

A recorded folder is skipped, so a stopped run resumes; a failed job leaves no
folder and is listed at the end (its consoles are in --work).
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
    """A module of this folder under a name of its own (horridge_shocks has a make_cmf too)."""
    key = f"gtap6_shocks_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TOOLS / f"{name}.py")
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


make_cmf = _sibling("make_cmf")

TOOLS_FOLDER = "gtap6_shocks"  # hashed as the input "tools" of every record
MODEL_FOLDER = make_cmf.MODEL  # gtap.tab: hashed as the record's model
EXES = {"tablo.exe": "gp", "gemsim.exe": "gp", "sltoht.exe": "gp"}


def jobs(
    *,
    root: Path = DATA_ROOT,
    work: Path | None = None,
    gp: PurePath = PureWindowsPath(r"C:\GP"),
) -> list[rp.Job]:
    """The 30 jobs: dataset, then shock, then closure."""
    p = rp.Paths(
        root, (work or rp._default_work()).resolve(), PureWindowsPath("C:/"), gp
    )
    model = root / MODEL_FOLDER
    out = []
    for ds in make_cmf.DATASETS:
        data = root / "gtap6" / ds
        cmf_dir = root / make_cmf.CMF_DIR / ds
        for shock in make_cmf.SHOCKS:
            for closure in make_cmf.CLOSURES:
                exp = f"{shock}_{closure}"
                out.append(rp.Job(
                    group="gtap6-shocks", name=f"gemsim_{exp}", model="gtap6", dataset=ds,
                    folder=data / f"gemsim_{exp}", tool="gemsim", script="gtap6_job.py",
                    args=("--experiment", exp, "--model-dir", str(model), "--data-dir", str(data),
                          "--cmf-dir", str(cmf_dir),
                          *(a for e in EXES for a in (f"--{e.removesuffix('.exe')}", str(p.exe(e))))),
                    data_dir=data, variant={"experiment": exp},
                    inputs={"tools": root / TOOLS_FOLDER},
                    externals={e: p.exe(e) for e in EXES}, external_release=EXES,
                    solver="gemsim", needs=(data, model, root / TOOLS_FOLDER), work=p.work,
                ))  # fmt: skip
    return out


def job_command(job: rp.Job, *, gp_release: str, root: Path = DATA_ROOT) -> list[str]:
    """write_source.py recording gtap6_job.py for one job."""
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
        help="run only this folder name (e.g. gemsim_tariff_std); repeatable",
    )
    ap.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help=f"some of {' '.join(make_cmf.DATASETS)}",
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
        unknown = sorted(set(args.datasets) - set(make_cmf.DATASETS))
        if unknown:
            print(f"unknown --datasets {unknown}; valid: {list(make_cmf.DATASETS)}",
                  file=sys.stderr)  # fmt: skip
            return 2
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
