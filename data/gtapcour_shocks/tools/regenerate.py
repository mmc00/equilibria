"""Record GTAPCOUR (IRTSPROF) with 17 experiments on gtapcour_28x3 (MAR-274).

Runs on the Windows machine with GEMPACK (tablo, gemsim, sltoht in C:\\GP): 17
GEMSIM jobs, each recorded by ``write_source.py`` into
``data/gtapcour/gtapcour_28x3/gemsim_<experiment>/`` with the variants
``experiment: <name>`` and ``steps: 20-40-60``. The model is gtapcour.tab of
data/gtapcour/gempack_rungtap375_irtsprof (RunGTAP 3.75, IRTSPROF: GTAP 6.1 with
Cournot oligopoly, increasing returns to scale and entry/exit), compiled in every
job with the package's gtapcour.sti (condensed; ``tablo -sti gtapcour.sti``, its
Fortran answer ``wfp`` turned into ``pgs``); make_cmf.py wrote the .cmf files under
data/gtapcour_shocks/cmf/; gtapcour_job.py solves one job (Gragg 20-40-60, no
automatic accuracy or subintervals).

- experiments: ftenfenr ftenfetr ftnefenr ftnefetr ftneuntr (Morocco-EU free trade
  area) and mlenfenr mlenfetr mlenuntr mlnefenr mlnefetr mlneuntr (multilateral, all
  tariffs -30 %): ft/ml, en/ne (entry/exit or no entry), fe/un (full employment or
  unemployment), nr/tr (no tax replacement or tax replacement)
- dataset: gtapcour_28x3 (28 commodities, 3 regions: MOR, EU, ROW)

This folder is separate from data/gtap7/gempack/tools on purpose: every GEMPACK
record hashes that one, and a change there would make them all stale.

Runbook (PowerShell on the Windows laptop, in the repo; replace 11.3.004 by the
release tablo/gemsim/sltoht print):

    git fetch origin
    git switch data/gtapcour-gemsim-refs
    git pull
    uv sync --dev
    # the job list, nothing runs
    uv run python data/gtapcour_shocks/tools/regenerate.py --gp-release 11.3.004 --dry-run
    # one job first (the time is not known: the dataset is small, 28x3, but this
    # model has IRTS and Cournot blocks; look at this one before the rest)
    uv run python data/gtapcour_shocks/tools/regenerate.py --gp-release 11.3.004 `
        --only gemsim_ftenfenr
    # then all 17 (a recorded folder is skipped)
    uv run python data/gtapcour_shocks/tools/regenerate.py --gp-release 11.3.004
    uv run pytest tests/data/test_data_tree.py
    git add data/gtapcour
    git commit -m "data(gtapcour): GEMSIM references, 17 experiments at Gragg 20-40-60 (MAR-274)"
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
    """A module of this folder under a name of its own (other shocks folders have a make_cmf too)."""
    key = f"gtapcour_shocks_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TOOLS / f"{name}.py")
        assert spec and spec.loader
        sys.modules[key] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[key])
    return sys.modules[key]


make_cmf = _sibling("make_cmf")

TOOLS_FOLDER = "gtapcour_shocks"  # hashed as the input "tools" of every record
MODEL_FOLDER = make_cmf.MODEL  # gtapcour.tab: hashed as the record's model
DATASET = "gtapcour_28x3"
STEPS = "20-40-60"
EXES = {"tablo.exe": "gp", "gemsim.exe": "gp", "sltoht.exe": "gp"}


def jobs(
    *,
    root: Path = DATA_ROOT,
    work: Path | None = None,
    gp: PurePath = PureWindowsPath(r"C:\GP"),
) -> list[rp.Job]:
    """The 17 jobs, in make_cmf.EXPERIMENTS order."""
    p = rp.Paths(
        root, (work or rp._default_work()).resolve(), PureWindowsPath("C:/"), gp
    )
    model = root / MODEL_FOLDER
    data = root / make_cmf.DATASET
    cmf_dir = root / make_cmf.CMF_DIR
    return [
        rp.Job(
            group="gtapcour-shocks", name=f"gemsim_{exp}", model="gtapcour", dataset=DATASET,
            folder=data / f"gemsim_{exp}", tool="gemsim", script="gtapcour_job.py",
            args=("--experiment", exp, "--model-dir", str(model), "--data-dir", str(data),
                  "--cmf-dir", str(cmf_dir),
                  *(a for e in EXES for a in (f"--{e.removesuffix('.exe')}", str(p.exe(e))))),
            data_dir=data, variant={"experiment": exp, "steps": STEPS},
            inputs={"tools": root / TOOLS_FOLDER},
            externals={e: p.exe(e) for e in EXES}, external_release=EXES,
            solver="gemsim", needs=(data, model, root / TOOLS_FOLDER), work=p.work,
        )
        for exp in make_cmf.EXPERIMENTS
    ]  # fmt: skip


def job_command(job: rp.Job, *, gp_release: str, root: Path = DATA_ROOT) -> list[str]:
    """write_source.py recording gtapcour_job.py for one job."""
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
    args = ap.parse_args(argv)  # fmt: skip

    root = args.data_root.resolve()
    work = (args.work or rp._default_work()).resolve()
    if work.is_relative_to(DATA_ROOT) or work.is_relative_to(root):
        print(
            f"--work {work} is under data/: programs never run there", file=sys.stderr
        )
        return 2
    every = jobs(root=root, work=work, gp=args.gp)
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
