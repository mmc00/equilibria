"""Record GTAPCOUR on gtapcour_3x3 and gtapcour_10x10 with RunGTAP's gtapcour.exe on the VM (MAR-290).

The six jobs of make_cmf.EXPERIMENTS on each dataset, each solved by
data/gtapcour_rungtap/tools/rungtap_vm_job.py over ssh on a VM with RunGTAP 3.75
extracted (no GEMPACK licence needed) and recorded by ``write_source.py`` into
``data/gtapcour/<dataset>/gempack_<experiment>/`` with tool ``gempack`` and the
variants ``experiment: <name>`` and ``steps: 20-40-60``, as the 28x3's VM records.

    uv run python data/gtapcour_datasets/tools/record_vm.py --host Administrator@<vm> \\
        --rungtap-zip ~/Downloads/rungtap_v375_202205.zip            # all twelve
    uv run python data/gtapcour_datasets/tools/record_vm.py ... --only gtapcour_3x3/ftnefenr --dry-run

A recorded folder is skipped; a failed job leaves no folder.
"""

from __future__ import annotations

import argparse
import importlib.util
import shlex
import subprocess
import sys
from pathlib import Path

from equilibria.sources import DATA_ROOT

TOOLS = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location(
    "gtapcour_datasets_make_cmf", TOOLS / "make_cmf.py"
)
assert spec and spec.loader
make_cmf = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = make_cmf  # dataclasses look the module up
spec.loader.exec_module(make_cmf)

VM_JOB = TOOLS.parents[1] / "gtapcour_rungtap" / "tools" / "rungtap_vm_job.py"
VERSION, PROGRAM = "IRTSPROF", "gtapcour"
DATA_FILES = ("sets.har", "default.prm", "basedata.har")
STEPS = "20-40-60"


def command(
    dataset: str, exp: str, args: argparse.Namespace, root: Path = DATA_ROOT
) -> list[str]:
    data = root / "gtapcour" / dataset
    folder, model = data / f"gempack_{exp}", root / make_cmf.MODEL
    job = [sys.executable, str(VM_JOB), "--experiment", exp, "--host", args.host,
           "--rungtap", args.rungtap, "--version", VERSION, "--program", PROGRAM,
           "--model-dir", str(model), "--data-dir", str(data),
           "--cmf-dir", str(root / make_cmf.CMF_DIR / dataset), "--data-files", *DATA_FILES,
           "--out", str(folder)]  # fmt: skip
    return [sys.executable, str(root.parent / "scripts" / "dev" / "write_source.py"),
            "--data-root", str(root), "--folder", str(folder), "--kind", "result",
            "--model", "gtapcour", "--dataset", dataset, "--tool", "gempack",
            "--tool-version", "rungtap-3.75", "--variant", f'experiment="{exp}"',
            "--variant", f'steps="{STEPS}"', "--phases", "shock", "--model-file", str(model),
            "--data-dir", str(data), "--input", f"tools={root / TOOLS.parent.name}",
            "--input", f"vm_job={root / VM_JOB.parents[1].name}",
            "--external", f"rungtap.zip={args.rungtap_zip}@3.75-202205", "--solver", PROGRAM,
            "--notes", f"Solved on a Windows VM over ssh by RunGTAP 3.75's {VERSION}\\{PROGRAM}.exe"
            " (no GEMPACK licence); the machine block is the Mac that ran write_source;"
            " vm.txt names the VM and the sha256 of the program and of sltohta.exe.",
            "--", *job]  # fmt: skip


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--host", required=True, help="user@vm, ssh with a key")
    ap.add_argument("--rungtap", default="C:\\rungtap375", help="RunGTAP on the VM")
    ap.add_argument(
        "--rungtap-zip", type=Path, required=True, help="the zip RunGTAP came from"
    )
    ap.add_argument("--only", nargs="*", help="<dataset>/<experiment> names")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    args.rungtap_zip = args.rungtap_zip.expanduser().resolve()
    jobs = [(d, e) for d in make_cmf.REGIONS for e in make_cmf.EXPERIMENTS
            if not args.only or f"{d}/{e}" in args.only]  # fmt: skip
    failed = []
    for dataset, exp in jobs:
        folder = DATA_ROOT / "gtapcour" / dataset / f"gempack_{exp}"
        if (folder / "source.yaml").exists():
            print(f"skip {dataset}/{exp}: recorded")
            continue
        cmd = command(dataset, exp, args)
        if args.dry_run:
            print(shlex.join(cmd))
            continue
        folder.mkdir(parents=True, exist_ok=True)
        if subprocess.run(cmd).returncode:
            failed.append(f"{dataset}/{exp}")
            for f in folder.iterdir():
                f.unlink()
            folder.rmdir()
    print(f"{len(jobs)} job(s), failed: {failed or 'none'}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
