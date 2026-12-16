"""Record GTAP 6.2 with RunGTAP's CORRSENS program on the Windows VM (MAR-326).

The jobs of make_cmf.py (5 shocks x 2 closures per dataset), each solved by
corrsens_job.py over ssh and recorded by ``write_source.py`` into
``data/gtap6/<dataset>/gemsim_<shock>_<closure>/`` with tool ``gemsim`` and the
variant ``experiment: <shock>_<closure>``, the names the parity test asks for
(equilibria.templates.gtap6.cmf). The tool version ``rungtap-3.75`` and the notes
say the program is RunGTAP's, not GEMSIM. write_source runs on the Mac, so its
machine block is the Mac's; vm.txt in each folder names the VM, the program and
sltohta with their sha256.

    uv run python data/gtap6_rungtap/tools/regenerate.py --host Administrator@<vm> \
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip --datasets gtap6_3x3
    uv run python data/gtap6_rungtap/tools/regenerate.py ... --only endow_std --dry-run

A recorded folder is skipped; a failed job leaves no folder.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location(
    "gtap6_rungtap_make_cmf", TOOLS / "make_cmf.py"
)
assert _spec and _spec.loader
make_cmf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_cmf)


def jobs(datasets: tuple[str, ...] = make_cmf.DATASETS) -> list[tuple[str, str]]:
    """(dataset, experiment): dataset, then shock, then closure."""
    return [(ds, f"{s}_{c}") for ds in datasets for s in make_cmf.SHOCKS for c in make_cmf.CLOSURES]  # fmt: skip


def folder(dataset: str, exp: str, root: Path = DATA_ROOT) -> Path:
    return root / "gtap6" / dataset / f"gemsim_{exp}"


def command(dataset: str, exp: str, args: argparse.Namespace, root: Path = DATA_ROOT) -> list[str]:  # fmt: skip
    out, data, model = (
        folder(dataset, exp, root),
        root / "gtap6" / dataset,
        root / make_cmf.MODEL,
    )
    job = [sys.executable, str(TOOLS / "corrsens_job.py"), "--dataset", dataset,
           "--experiment", exp, "--host", args.host, "--rungtap", args.rungtap,
           "--out", str(out)]  # fmt: skip
    return [sys.executable, str(root.parent / "scripts" / "dev" / "write_source.py"),
            "--data-root", str(root), "--folder", str(out), "--kind", "result",
            "--model", "gtap6", "--dataset", dataset, "--tool", "gemsim",
            "--tool-version", "rungtap-3.75", "--variant", f'experiment="{exp}"',
            "--phases", "shock", "--model-file", str(model), "--data-dir", str(data),
            "--input", f"tools={root / TOOLS.parent.name}",
            "--external", f"rungtap.zip={args.rungtap_zip}@3.75-202205", "--solver", "gtap",
            "--notes", "Solved on a Windows VM over ssh by RunGTAP 3.75's CORRSENS\\gtap.exe"
            " (GTAP 6.2 plus a sensitivity add-on, switched off; the base has ESBM = 2*ESBD,"
            " no GEMPACK licence), not GEMSIM; the machine block is the Mac that ran"
            " write_source; vm.txt names the VM and the sha256 of the program and of sltohta.exe.",
            "--", *job]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument(
        "--rungtap-zip", type=Path, required=True, help="the zip RunGTAP came from"
    )
    ap.add_argument("--datasets", nargs="*", default=list(make_cmf.DATASETS))
    ap.add_argument("--only", nargs="*", help="experiment names")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.rungtap_zip = args.rungtap_zip.expanduser().resolve()
    todo = [
        (d, e) for d, e in jobs(tuple(args.datasets)) if not args.only or e in args.only
    ]
    failed = []
    for ds, exp in todo:
        out = folder(ds, exp)
        if (out / "source.yaml").exists():
            print(f"skip {ds} {exp}: recorded")
            continue
        cmd = command(ds, exp, args)
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        if subprocess.run(cmd).returncode:
            failed.append(f"{ds} {exp}")
            shutil.rmtree(out, ignore_errors=True)
    print(f"{len(todo)} job(s), failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
